# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Pictures of the studio window with its 3D view, in the light and the dark look, for a person to look at.

    xvfb-run -a -s "-screen 0 1920x1080x24" env QT_QPA_PLATFORM=xcb PYTHONPATH=python/src \
        python python/tools/studio_shots.py OUT_DIR [--robot ur10e]

Needs a display with OpenGL (an X server; Xvfb with Mesa's software renderer is enough), PySide6 and the _lithocam
core (LITHOCAM_CORE). The offscreen plug-in draws no 3D view on Windows (the null renderer), so this is the way to
see it without a desktop. The window is grabbed from the screen, as the studio's --smoke does. Writes
OUT_DIR/studio_light.png, OUT_DIR/studio_dark.png and OUT_DIR/studio_shots.txt (platform, picture sizes, the log)."""
import sys
import time
from pathlib import Path


def main(argv) -> int:
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    robot = argv[argv.index("--robot") + 1] if "--robot" in argv else None
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    A.offscreen_guard()
    app = QApplication.instance() or QApplication(argv[:1])
    app.setStyle("Fusion")
    w = A.Studio()
    if robot:
        w._set_robot(robot)
        w._demo()
    w.resize(1600, 960)
    w.show()
    facts = ["platform {}".format(QGuiApplication.platformName())]

    def settle(seconds):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            app.processEvents()
            time.sleep(0.02)

    settle(4.0)
    for look in ("light", "dark"):
        w.set_colour_mode(look, save=False)
        settle(2.0)
        g = w.frameGeometry()
        pm = QApplication.primaryScreen().grabWindow(0, g.x(), g.y(), g.width(), g.height())
        path = out / "studio_{}.png".format(look)
        pm.save(str(path))
        facts.append("{}: {} x {} px -> {}".format(look, pm.width(), pm.height(), path.name))
    facts.append("log:\n" + w.log.toPlainText())
    (out / "studio_shots.txt").write_text("\n".join(facts), encoding="utf-8")
    print("\n".join(facts[:3]))
    w.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
