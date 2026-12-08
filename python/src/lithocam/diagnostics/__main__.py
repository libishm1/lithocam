# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python -m lithocam.diagnostics {write,bundle,explain,codes} (see lithocam.diagnostics)."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lithocam.diagnostics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="diagnostic records of a result file or record JSON, as JSON lines")
    w.add_argument("src")
    w.add_argument("-o", "--out", required=True)
    b = sub.add_parser("bundle", help="a debug bundle zip of a run folder or one record")
    b.add_argument("src")
    b.add_argument("-o", "--out", required=True)
    b.add_argument("--max-mb", type=float, default=20.0, help="files over this are left out and listed")
    b.add_argument("--allow-large", action="store_true", help="include files over --max-mb")
    b.add_argument("--user", action="append", default=[], help="another name to redact")
    b.add_argument("--include-inputs", action="store_true",
                   help="ship the files the station names inside the run folder (part mesh ...); else by hash")
    e = sub.add_parser("explain", help="plain-text summary grouped by code")
    e.add_argument("src")
    e.add_argument("--worst", type=int, default=3)
    sub.add_parser("codes", help="every code the writer can emit, with its family")
    a = ap.parse_args(argv)
    if a.cmd == "write":
        from . import records as R
        n = R.write_jsonl(a.out, R.from_any(a.src))
        print("{} records -> {}".format(n, a.out))
    elif a.cmd == "bundle":
        from . import bundle as B
        m = B.build(a.src, a.out, a.max_mb, a.allow_large, a.user, a.include_inputs)
        print("{} records, {} files in, {} left out, {} external -> {}".format(
            m["records"], len(m["included"]), len(m["excluded"]), len(m["external"]), a.out))
        for x in m["excluded"]:
            print("  left out: {}: {}".format(x["name"], x["reason"]))
    elif a.cmd == "explain":
        from . import explain as X
        sys.stdout.write(X.summary(X.load(a.src), a.worst))
    else:
        from . import codes as C
        print(json.dumps(C.all_codes(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
