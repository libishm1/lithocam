# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""UR20 and UR30 display meshes the user fetches: Universal Robots' own files, never part of lithocam.

Universal Robots licenses the UR20 and UR30 meshes of Universal_Robots_ROS2_Description under its "Terms and
Conditions for Use of Graphical Documentation" (meshes/ur20/LICENSE.txt), not under an open-source licence. lithocam
ships none of them. Its UR20 and UR30 cells (cells/ur20.urdf, cells/ur30.urdf) carry lithocam's own cylinders and
boxes (cells/make_cells.py ur_e_shapes) for collision checks and display. A user who accepts UR's terms can fetch
UR's files with tools/fetch_ur_meshes.py into the user's cache folder (cache_root()); the studio then draws them
instead of the shapes. Collision checks always use the shapes.

Every file is pinned: repository commit COMMIT, size and SHA-256 in FILES. A file that does not match is refused when
fetched and ignored when drawn.
"""
from __future__ import annotations

import hashlib
import math
import os
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO = "UniversalRobots/Universal_Robots_ROS2_Description"
COMMIT = "0eb1a861f7772fceb38510d90fa2f98ec668070c"          # 2026-11-03, the commit cells/make_cells.py UR_E_KIN reads
RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
ROBOTS = ("ur20", "ur30")
# (repository path, size in bytes, SHA-256) of the git blobs at COMMIT (LF line ends, as GitHub serves them); the
# texture PNGs are not fetched (the studio draws the COLLADA colours)
FILES: Tuple[Tuple[str, int, str], ...] = (
    ("meshes/ur20/LICENSE.txt", 13520, "f173efc8bd4b0ffaec2280b2dd126805ff7dddee8758b3d869132afc1776daa8"),
    ("meshes/ur20/collision/base.stl", 21884, "455a01c50280f986471a86fefe1b2b3e86f7f1afd9fb32493a4febc42d0388f0"),
    ("meshes/ur20/collision/forearm.stl", 124384, "4bd860969e56358c6aed65be1268b13a83535541aacac746323dcff217d3a815"),
    ("meshes/ur20/collision/shoulder.stl", 27084, "f20bd5197388f050d5cf752ff980b4a117b8559d4dc5b0ba95a52f9c3e76d182"),
    ("meshes/ur20/collision/upperarm.stl", 121484, "0093cb733ea040e9ec715b9b4a5add42961ab99efab752abd0c0b1e933a578fa"),
    ("meshes/ur20/collision/wrist1.stl", 36484, "19bc042d09f58aa2a0646dead171955f4d6f3518ef9b4c5a99ba6b565536532e"),
    ("meshes/ur20/collision/wrist2.stl", 28084, "0a2972fb64f334297bc8bdd42e343f572f109bdbfd867a93785763d9b4095740"),
    ("meshes/ur20/collision/wrist3.stl", 15784, "d985f80bc6ab8d6979e9e9267c1ac2442a804d9905022b1fd77eb1dbb7de93f4"),
    ("meshes/ur20/visual/base.dae", 411209, "dc5673ad78ac29b3c3f6ddd7465529af5eedbd3b76fdf4d2940b0ec2ce05762c"),
    ("meshes/ur20/visual/forearm.dae", 772257, "1b9523f0122f7b186a0b0223636b0713e908536f4812cb7ef3ead227e310f09b"),
    ("meshes/ur20/visual/shoulder.dae", 202604, "4ac24b17acd73d47d6f4c213e2786abe4d491600363591790ceaa8f601474e20"),
    ("meshes/ur20/visual/upperarm.dae", 727975, "550f87116f6f75588ee1ab028a1413cffe45546e5bda39a7e22a56888de9a4ad"),
    ("meshes/ur20/visual/wrist1.dae", 382017, "40e172b209db1a89f2bc74e4120ab751ba6ca7a13b80aba4fc286280902e6483"),
    ("meshes/ur20/visual/wrist2.dae", 259816, "ba20b26ac45e934efc804d3376fe5bf0d2c2fda6f9563a48b60d926e76404a43"),
    ("meshes/ur20/visual/wrist3.dae", 379595, "8440f202606a4c1325a2f31b45ae19ab439c99db0842f2ce7637dd789563ead9"),
    ("meshes/ur30/LICENSE.txt", 13520, "f173efc8bd4b0ffaec2280b2dd126805ff7dddee8758b3d869132afc1776daa8"),
    ("meshes/ur30/collision/forearm.stl", 177984, "acf3e7e253a043dafea387bec638f9502c17023bab30e250cdd3c716b7463a1b"),
    ("meshes/ur30/collision/upperarm.stl", 140684, "d672523507a5d6dc70a3478f8d61b5154f93beaed5a5026ad27215ccb77e4db2"),
    ("meshes/ur30/visual/forearm.dae", 839773, "70765d5e0ead8cffb7913c949a665e902e168696e7892b3525190236e389ff02"),
    ("meshes/ur30/visual/upperarm.dae", 739883, "e36ac8d9508459e6d6b56b488da5e2cf12525319d9e1aa5d681cbb6d564d40b0"),
)
# config/<robot>/visual_parameters.yaml at COMMIT (BSD-3-Clause): mesh file and mesh_offset (x y z m, roll pitch yaw
# rad) per link, in the link frames of cells/ur20.urdf (the base mesh's own yaw pi cancels the base_link_inertia turn
# that make_cells folds into shoulder_pan_joint). The UR30 uses the UR20 base, shoulder and wrist files (config/ur30/
# visual_parameters.yaml lines 8, 12, 25, 29, 77, 81, 94, 98, 111, 115).
_D90 = math.pi / 2
OFFSETS: Dict[str, Tuple[str, Tuple[float, float, float], Tuple[float, float, float]]] = {
    "base_link": ("base", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),                    # lines 13-19
    "shoulder_link": ("shoulder", (0.0, 0.0, 0.0), (0.0, 0.0, math.pi)),        # lines 30-36
    "upper_arm_link": ("upperarm", (0.0, 0.0, 0.26), (_D90, 0.0, -_D90)),      # lines 48-54
    "forearm_link": ("forearm", (0.0, 0.0, 0.043), (_D90, 0.0, -_D90)),        # lines 65-71
    "wrist_1_link": ("wrist1", (0.0, 0.0, -0.0775), (_D90, 0.0, 0.0)),         # lines 82-88
    "wrist_2_link": ("wrist2", (0.0, 0.0, -0.0749), (0.0, 0.0, 0.0)),           # lines 99-105
    "wrist_3_link": ("wrist3", (0.0, 0.0, -0.07), (_D90, 0.0, 0.0)),           # lines 116-122
}
# UR terms 1.4.3: shown with pictures of UR products based on the meshes, where the medium allows
COPYRIGHT_LINE = ("\u00a9 2023 Universal Robots A/S. Use hereof is subject to Universal Robots A/S\u2019 Terms and "
                  "Conditions for Use of Graphical Documentation.")
TERMS_URL = "https://github.com/{}/blob/{}/meshes/ur20/LICENSE.txt".format(REPO, COMMIT)
TERMS_NOTICE = (
    "Universal Robots' UR20 and UR30 meshes are NOT open source and are NOT part of lithocam.\n"
    "They are licensed by Universal Robots A/S under its 'Terms and Conditions for Use of Graphical Documentation'\n"
    "(the LICENSE.txt in meshes/ur20 and meshes/ur30 of {repo}, commit {commit}:\n"
    " {url}).\n"
    "Read those terms before you use the files. Among them: Universal Robots owns derivative works (2.2), and\n"
    "pictures of its products based on the files carry this line where the medium allows (1.4.3):\n"
    "  " + COPYRIGHT_LINE + "\n"
    "lithocam uses the files for display only, from your cache folder; collision checks use lithocam's own\n"
    "shapes. The terms file is saved next to the meshes.\n"
    "Fetch them only if you accept those terms: run again with --accept-ur-terms.").format(
        repo=REPO, commit=COMMIT, url=TERMS_URL)


def cache_root() -> Path:
    """<lithocam data cache>/ur_meshes/<commit>: the repository paths of FILES below it (outside the repository)."""
    from .statue import cache_dir
    return cache_dir() / "ur_meshes" / COMMIT[:12]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _match(data: bytes, size: int, digest: str) -> Optional[bytes]:
    """The pinned bytes from `data`: as they are, or with CRLF line ends undone (a git checkout with core.autocrlf
    converts the text files); None when neither matches the size and SHA-256 exactly."""
    if len(data) == size and sha256(data) == digest:
        return data
    lf = data.replace(b"\r\n", b"\n")
    if lf is not data and len(lf) == size and sha256(lf) == digest:
        return lf
    return None


def http_get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "lithocam"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch(accept_terms: bool, from_local: Optional[str] = None, dest: Optional[Path] = None,
          get: Callable[[str], bytes] = http_get, log: Callable[[str], None] = print) -> Path:
    """Copy every file of FILES into `dest` (default cache_root()), each checked against its size and SHA-256.
    `from_local`: a local copy of the repository (its root folder) instead of the network. Raises PermissionError
    without `accept_terms` and ValueError naming each file that does not match; nothing is written then."""
    if not accept_terms:
        raise PermissionError(TERMS_NOTICE)
    dest = Path(dest) if dest is not None else cache_root()
    got, bad = {}, []
    for path, size, digest in FILES:
        if from_local is not None:
            src = Path(from_local) / path
            data = src.read_bytes() if src.is_file() else b""
            where = str(src)
        else:
            where = RAW.format(repo=REPO, commit=COMMIT, path=path)
            data = get(where)
        ok = _match(data, size, digest)
        if ok is None:
            bad.append("{} ({} bytes, sha256 {}; expected {} bytes, {})".format(where, len(data), sha256(data), size,
                                                                                digest))
        else:
            got[path] = ok
    if bad:
        raise ValueError("refused, nothing written: {} file(s) do not match the pinned SHA-256:\n  {}".format(
            len(bad), "\n  ".join(bad)))
    for path, data in got.items():
        out = dest / path
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, out)
        log("  {}  {} bytes  sha256 {}".format(path, len(data), sha256(data)))
    (dest / "SOURCE.txt").write_text(
        "Universal Robots meshes, {} commit {}, fetched by lithocam tools/fetch_ur_meshes.py.\n"
        "Licence: Universal Robots A/S' Terms and Conditions for Use of Graphical Documentation (LICENSE.txt in\n"
        "meshes/ur20 and meshes/ur30). Not open source. Not part of lithocam.\n".format(REPO, COMMIT),
        encoding="utf-8")
    return dest


_VERIFIED: Dict[str, bool] = {}


def present(root: Optional[Path] = None) -> bool:
    """Every file of FILES is in `root` (default cache_root()) with its pinned size and SHA-256 (checked once per
    process and folder)."""
    root = Path(root) if root is not None else cache_root()
    key = str(root)
    if key not in _VERIFIED:
        ok = True
        for path, size, digest in FILES:
            p = root / path
            try:
                ok = p.is_file() and p.stat().st_size == size and sha256(p.read_bytes()) == digest
            except OSError:
                ok = False
            if not ok:
                break
        _VERIFIED[key] = ok
    return _VERIFIED[key]


def mesh_file(robot: str, link: str, kind: str = "visual", root: Optional[Path] = None) -> Path:
    """The fetched file of a UR20/UR30 link: visual .dae or collision .stl."""
    stem = OFFSETS[link][0]
    folder = "ur30" if robot == "ur30" and stem in ("upperarm", "forearm") else "ur20"
    root = Path(root) if root is not None else cache_root()
    return root / "meshes" / folder / kind / (stem + (".dae" if kind == "visual" else ".stl"))


def shown(name: str, root: Optional[Path] = None) -> bool:
    """True when the studio draws UR's fetched meshes for robot 
ame (the same test as apply_display): the studio then
    shows COPYRIGHT_LINE."""
    return name in ROBOTS and present(root)


def apply_display(robot_model, name: str, root: Optional[Path] = None) -> bool:
    """Replace the arm links' visuals of a studio Robot (lithocam.studio.kinematics) of the UR20 or UR30 by UR's
    visual meshes when the user has fetched them (present()); the wire bow and other links are kept. Returns True
    when replaced. Collision geometry is not touched (it is in the URDF, read by Tesseract)."""
    if name not in ROBOTS or not present(root):
        return False
    from .studio.kinematics import Visual, transform
    for link, (_stem, xyz, rpy) in OFFSETS.items():
        if link in robot_model.visuals:
            robot_model.visuals[link] = [Visual(str(mesh_file(name, link, root=root)), transform(xyz, rpy))]
    return True


__all__: Sequence[str] = ("REPO", "COMMIT", "FILES", "OFFSETS", "TERMS_NOTICE", "cache_root", "fetch", "present",
                          "mesh_file", "apply_display", "shown", "COPYRIGHT_LINE")
