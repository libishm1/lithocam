# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Fetch Universal Robots' UR20 and UR30 display meshes into your lithocam cache folder (you run this, not lithocam).

    python tools/fetch_ur_meshes.py                      prints UR's terms notice and stops
    python tools/fetch_ur_meshes.py --accept-ur-terms    downloads the pinned files from GitHub
    python tools/fetch_ur_meshes.py --accept-ur-terms --from-local <copy of Universal_Robots_ROS2_Description>

The files are Universal Robots A/S' property under its "Terms and Conditions for Use of Graphical Documentation", not
open source and not part of lithocam. They are read from UniversalRobots/Universal_Robots_ROS2_Description at commit
lithocam.ur_meshes.COMMIT, every file checked against its pinned size and SHA-256 (lithocam.ur_meshes.FILES); one
mismatch and nothing is written. They are saved below lithocam.ur_meshes.cache_root() (%LOCALAPPDATA%/lithocam/data/
ur_meshes/<commit> on Windows, ~/.cache/lithocam/ur_meshes/<commit> elsewhere, or $LITHOCAM_DATA/ur_meshes/<commit>),
never in the repository. The studio then draws them for the UR20 and UR30 cells; collision checks keep lithocam's own
shapes. --from-local takes a local copy instead of the network (a git checkout with CRLF line ends is accepted: the
check undoes them). Exit status: 0 written or already present, 2 terms not accepted, 1 refused.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from lithocam import ur_meshes  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--accept-ur-terms", action="store_true",
                    help="you have read and accept Universal Robots' Terms and Conditions for Use of Graphical "
                         "Documentation")
    ap.add_argument("--from-local", metavar="DIR", help="a local copy of Universal_Robots_ROS2_Description (its root "
                                                        "folder) instead of downloading")
    ap.add_argument("--dest", metavar="DIR", help="folder to write to (default: the lithocam cache folder)")
    a = ap.parse_args(argv)
    print(ur_meshes.TERMS_NOTICE)
    print()
    if not a.accept_ur_terms:
        print("Not fetched: --accept-ur-terms not given.")
        return 2
    dest = Path(a.dest) if a.dest else ur_meshes.cache_root()
    if ur_meshes.present(dest):
        print("Already present and matching: {}".format(dest))
        return 0
    print("Fetching {} files of {} at {} {} into {}".format(
        len(ur_meshes.FILES), ur_meshes.REPO, ur_meshes.COMMIT, "from " + a.from_local if a.from_local else
        "from GitHub", dest))
    try:
        ur_meshes.fetch(True, from_local=a.from_local, dest=dest)
    except (ValueError, OSError) as e:
        print("Refused: {}".format(e))
        return 1
    ur_meshes._VERIFIED.pop(str(dest), None)
    if not ur_meshes.present(dest):
        print("Refused: the written files do not read back with their SHA-256")
        return 1
    print("Done: {} files in {}. The studio draws them for the UR20 and UR30.".format(len(ur_meshes.FILES), dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
