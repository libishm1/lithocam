# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python -m tools.ui_journeys run --out DIR [--visible] [--only ...] [--size 1366x768] [--theme dark|light]
                                  [--heavy] [--timeout S] [--qms DIR]

Run from python/ with PYTHONPATH=src (and LITHOCAM_CORE). Offscreen unless --visible. Writes DIR/run.json,
DIR/V20_ui_journeys.md, DIR/png/*.png, DIR/contact_*.png and DIR/files/ (what the save dialogs were answered with).
--qms DIR also copies the Markdown record there as V20_ui_journeys_<date>_<families>.md."""
from __future__ import annotations

import argparse
import faulthandler
import os
import sys
from pathlib import Path


def _env(visible: bool):
    if not visible:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        # as tests/conftest.py: the offscreen plug-in on Windows has no font without QT_QPA_FONTDIR, and the sizes are
        # measured at 96 dpi and scale 1
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
        os.environ.setdefault("QT_SCALE_FACTOR", "1")
        os.environ.setdefault("QT_FONT_DPI", "96")
        if sys.platform == "win32":
            os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))


def build_window(visible: bool, size, theme: str):
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    A.offscreen_guard()
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("lithocam studio")
    app.setStyle("Fusion")
    if not visible:
        app.setFont(QFont("Segoe UI", 9))
    w = A.Studio(status=None)
    w.remember_layout = False
    w.ask_before_discard = False
    w.set_colour_mode(theme, save=False)
    w.show()
    w.showNormal()
    w.resize(*size)
    scr = w.screen() or app.primaryScreen()
    ag = scr.availableGeometry()
    w.move(ag.x(), ag.y())
    w.raise_()
    w.activateWindow()
    from .driver import settle
    settle(1500)
    return app, w


def run(args) -> int:
    size = tuple(int(v) for v in args.size.lower().split("x"))
    _env(args.visible)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    app, w = build_window(args.visible, size, args.theme)
    from . import journeys as J
    from . import record
    ctx = J.Ctx(app, w, out, args.visible, size, args.timeout, args.heavy)
    env = record.environment(args.visible, size, args.theme)
    env["only"] = args.only or "all"
    env["heavy"] = args.heavy
    if args.visible:
        ag = (w.screen() or app.primaryScreen()).availableGeometry()
        env["screen_available"] = "{} x {}".format(ag.width(), ag.height())
    todo = J.example_journeys(w, args.heavy) + J.menu_journeys() + J.op_journeys()
    todo = J.select(todo, args.only)
    print("{} journeys -> {}".format(len(todo), out), flush=True)
    done = []
    watchdog = open(out / "watchdog_stack.txt", "w")

    def on_step(j, rec):
        print("  {:<28} {:<22} {:<5} {:6.1f} s {}".format(j.id, rec["step"], rec["status"], rec["seconds"],
                                                       "; ".join(f["check"] for f in rec["findings"][:4])),
              flush=True)
    try:
        for k, j in enumerate(todo, 1):
            faulthandler.dump_traceback_later(args.timeout * 4 + 600, exit=True, file=watchdog)
            print("[{}/{}] {} {}".format(k, len(todo), j.id, j.title), flush=True)
            done.append(J.run_journey(ctx, j, on_step))
            record.write(out, env, done)                 # after every journey: a crash keeps what was done
        faulthandler.cancel_dump_traceback_later()
    finally:
        record.write(out, env, done)
        sheets = record.contact_sheets(out, done, visible=args.visible)
        print("record: {} ; contact sheets: {}".format(out / "V20_ui_journeys.md", ", ".join(sheets)), flush=True)
        if args.qms:
            import datetime
            q = Path(args.qms)
            q.mkdir(parents=True, exist_ok=True)
            fams = "".join(sorted({j["family"] for j in done}))
            (q / "V20_ui_journeys_{}_{}.md".format(datetime.date.today().isoformat(), fams)).write_text(
                (out / "V20_ui_journeys.md").read_text(encoding="utf-8"), encoding="utf-8")
        ctx.close()
        w.close()
    m = record.matrix(done)
    print(" ".join("{}: {} PASS {} FAIL {} SKIP".format(f, c["PASS"], c["FAIL"], c["SKIP"]) for f, c in m.items()))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.ui_journeys")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run journeys and write the record")
    r.add_argument("--out", required=True)
    r.add_argument("--visible", action="store_true", help="a real window on the screen (grabs are evidence)")
    r.add_argument("--only", default="", help="families a,b,c; ids ex:dome,op:drill,menu:Holes; prefixes op:print*")
    r.add_argument("--size", default="1366x768")
    r.add_argument("--theme", default="dark", choices=("dark", "light"))
    r.add_argument("--heavy", action="store_true", help="also the statue examples' full plans (quiet window only)")
    r.add_argument("--timeout", type=float, default=600.0, help="seconds a Generate or stock run may take")
    r.add_argument("--qms", default="", help="also copy the Markdown record into this folder")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
