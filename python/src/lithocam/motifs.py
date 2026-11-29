# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Relief examples from the author's own motif corpus, fetched at run time.

Corpus: Libish Murugesan (2026), "3D Mesh Corpus: Tamil Temple Bas-Relief Motifs, 4 temples, Brihadeshwara,
Rajagopalaswamy in Thanjavur, Narashimaswamy Namakal and Kulavilakkamman Temples, Kalamangalam
(Depth_Anything_3_Motifs_CLI)", Zenodo, doi 10.5281/zenodo.19846595, licence CC BY 4.0. The meshes are monocular
depth reconstructions (Depth Anything 3) from photographs: their depth is relative, not a survey.

Nothing of the corpus is in this repository. `fetch` reads one STL out of the corpus's ZIP files on Zenodo with HTTP
range requests (the archives are 1.6 to 6.7 GB; only the member is transferred), inflates it into the user cache
(lithocam.statue.cache_dir()/motif_corpus) and checks its size, CRC-32 and SHA-256 against CATALOG before use. A
cached copy is reused when its SHA-256 matches. The catalogue's checksums were taken from the files on Zenodo on
2026-11-14.
"""
from __future__ import annotations

import hashlib
import struct
import urllib.request
import zlib
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

RECORD = "19846595"
DOI = "10.5281/zenodo.19846595"
URL = "https://zenodo.org/records/{}/files/{{}}?download=1".format(RECORD)
LICENSE = "CC BY 4.0"
CREDIT = ("relief mesh from Libish Murugesan (2026), 3D Mesh Corpus: Tamil Temple Bas-Relief Motifs, Zenodo, "
          "doi 10.5281/zenodo.19846595, CC BY 4.0 (Depth Anything 3 reconstruction from a photograph; relative depth)")

# key -> archive, member, uncompressed size (bytes), CRC-32, SHA-256 of the member
CATALOG: Dict[str, Dict[str, object]] = {
    "kalamangalam_121101": {"zip": "kalamangalam_meshes.zip", "member": "kalamangalam_meshes/20260321_121101.stl",
                            "size": 122832784, "crc32": 3453783067,
                            "sha256": "77CAD14A9CC765096ADCEA3AEBE4C320E2EB3D9F2D071E36C7A7127C12D1E05E",
                            "site": "Kulavilakkamman temple, Kalamangalam"},
    "kalamangalam_114446": {"zip": "kalamangalam_meshes.zip", "member": "kalamangalam_meshes/20260321_114446.stl",
                            "size": 176605884, "crc32": 2135264087,
                            "sha256": "49DEA0554C1E14BA2DC19393F85279234194AB46439AA556AE74BA6ECDF3E6F1",
                            "site": "Kulavilakkamman temple, Kalamangalam"},
    "kalamangalam_motif9p": {"zip": "kalamangalam_meshes.zip", "member": "kalamangalam_meshes/motif9p.stl",
                             "size": 268514584, "crc32": 1624034407,
                             "sha256": "B6025C78F3BB3A0733CEC5206B13316D641B053D9B14F3E49F7BC2A29C7EB418",
                             "site": "Kulavilakkamman temple, Kalamangalam"},
}

RangeFn = Callable[[int, int], bytes]          # (first byte, last byte inclusive) -> bytes


def cache_dir() -> Path:
    from .statue import cache_dir as _c
    return _c() / "motif_corpus"


def http_range(url: str, timeout: float = 120.0) -> Tuple[RangeFn, int]:
    """(range reader, total size) of a URL that serves byte ranges."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "lithocam"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        n = int(r.headers["Content-Length"])

    def get(a: int, b: int) -> bytes:
        q = urllib.request.Request(url, headers={"Range": "bytes={}-{}".format(a, b), "User-Agent": "lithocam"})
        with urllib.request.urlopen(q, timeout=timeout) as r:
            data = r.read()
        if len(data) != b - a + 1:
            raise IOError("range {}-{} returned {} bytes (the server must honour ranges)".format(a, b, len(data)))
        return data
    return get, n


def zip_members(get: RangeFn, size: int) -> Dict[str, Dict[str, int]]:
    """Central directory of a (ZIP64-capable) archive: name -> method, compressed and uncompressed size, CRC-32, local
    header offset."""
    tail = get(max(0, size - 65558), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no ZIP end of central directory")
    total, cd_size, cd_off = struct.unpack_from("<HII", tail, i + 10)
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or total == 0xFFFF:
        j = tail.rfind(b"PK\x06\x06")
        total, cd_size, cd_off = struct.unpack_from("<QQQ", tail, j + 32)
    cd = get(cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        meth, = struct.unpack_from("<H", cd, p + 10)
        crc, cs, us = struct.unpack_from("<III", cd, p + 16)
        nl, el, cl = struct.unpack_from("<HHH", cd, p + 28)
        off, = struct.unpack_from("<I", cd, p + 42)
        name = cd[p + 46:p + 46 + nl].decode("utf-8", "replace")
        ex = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q + 4 <= len(ex):
            hid, hl = struct.unpack_from("<HH", ex, q)
            if hid == 1:
                k = q + 4
                if us == 0xFFFFFFFF:
                    us, = struct.unpack_from("<Q", ex, k)
                    k += 8
                if cs == 0xFFFFFFFF:
                    cs, = struct.unpack_from("<Q", ex, k)
                    k += 8
                if off == 0xFFFFFFFF:
                    off, = struct.unpack_from("<Q", ex, k)
            q += 4 + hl
        out[name] = {"method": meth, "csize": cs, "size": us, "crc32": crc, "offset": off}
        p += 46 + nl + el + cl
    return out


def extract_member(get: RangeFn, size: int, member: str, dest: Path, chunk: int = 8 << 20,
                   progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, object]:
    """Inflate one member to `dest` (written as dest.part, renamed when complete). Returns size, CRC-32, SHA-256."""
    m = zip_members(get, size).get(member)
    if m is None:
        raise KeyError("{} is not in the archive".format(member))
    if m["method"] not in (0, 8):
        raise ValueError("compression method {} is not read (stored and deflate are)".format(m["method"]))
    lh = get(m["offset"], m["offset"] + 29)
    if lh[:4] != b"PK\x03\x04":
        raise ValueError("bad local header for {}".format(member))
    nl, el = struct.unpack_from("<HH", lh, 26)
    start = m["offset"] + 30 + nl + el
    dz = zlib.decompressobj(-15) if m["method"] == 8 else None
    sha, crc, n = hashlib.sha256(), 0, 0
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with open(part, "wb") as f:
        for a in range(start, start + m["csize"], chunk):
            b = min(start + m["csize"], a + chunk) - 1
            raw = get(a, b)
            data = dz.decompress(raw) if dz else raw
            f.write(data)
            sha.update(data)
            crc = zlib.crc32(data, crc)
            n += len(data)
            if progress:
                progress(b - start + 1, m["csize"])
        if dz:
            data = dz.flush()
            f.write(data)
            sha.update(data)
            crc = zlib.crc32(data, crc)
            n += len(data)
    if n != m["size"] or (crc & 0xFFFFFFFF) != m["crc32"]:
        part.unlink()
        raise IOError("{}: size or CRC-32 differs from the archive's directory".format(member))
    part.replace(dest)
    return {"size": n, "crc32": crc & 0xFFFFFFFF, "sha256": sha.hexdigest().upper()}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def fetch(key: str, get: Optional[RangeFn] = None, size: int = 0, progress=None) -> Path:
    """Path of a catalogue relief in the user cache: reused when its SHA-256 matches, else read from Zenodo (or
    from `get`, `size`: a range reader of the archive, for tests) and checked against the catalogue."""
    if key not in CATALOG:
        raise KeyError("unknown relief '{}'; known: {}".format(key, ", ".join(CATALOG)))
    e = CATALOG[key]
    dest = cache_dir() / (key + ".stl")
    repo = Path(__file__).resolve().parents[3]
    try:
        dest.resolve().relative_to(repo)
        raise RuntimeError("the cache folder {} lies inside the repository; set LITHOCAM_DATA".format(dest.parent))
    except ValueError:
        pass
    if dest.is_file() and e["sha256"] and sha256(dest) == e["sha256"]:
        return dest
    if get is None:
        get, size = http_range(URL.format(e["zip"]))
    got = extract_member(get, size, str(e["member"]), dest, progress=progress)
    for k in ("size", "crc32", "sha256"):
        if e.get(k) is not None and got[k] != e[k]:
            dest.unlink()
            raise IOError("{} of {} differs: got {}, catalogue {}".format(k, key, got[k], e[k]))
    return dest
