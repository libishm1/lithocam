# -*- mode: python ; coding: utf-8 -*-
# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""PyInstaller one-folder build of lithocam studio, from an INSTALLED lithocam wheel (packaging/README.md).

    <venv>/python -m PyInstaller --noconfirm --distpath DIST --workpath WORK packaging/lithocam_studio.spec

The venv holds the wheel with the extras studio, ruled and brep (Windows: and robot). The package data of the wheel
(cells/, robot descriptors, fonts, post plug-ins) is collected whole; PySide6 is collected whole so that the Qt3D
plug-ins (sceneparsers, geometryloaders, renderers) and the platform plug-ins are present; Qt stays in its own shared
libraries (LGPL dynamic linking). On Linux Tesseract is not installed in the venv and is skipped.
"""
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, collect_submodules

here = os.path.dirname(os.path.abspath(SPEC))
datas, binaries, hiddenimports = [], [], []


def take(pkg):
    d, b, h = collect_all(pkg)
    datas.extend(d)
    binaries.extend(b)
    hiddenimports.extend(h)


take("lithocam")                 # core modules, cells/, fonts, tool library, schemas, post plug-ins
take("PySide6")                  # Qt, Qt3D and their plug-ins
take("shiboken6")
take("OCP")                      # OpenCascade bindings
try:                             # the wheel of cadquery-ocp keeps its shared libraries in a side folder
    binaries.extend(collect_dynamic_libs("cadquery_ocp"))
except Exception:                # noqa: BLE001
    pass
if sys.platform == "win32":
    take("tesseract_robotics")   # Tesseract, OMPL, Bullet, FCL and their data files
    try:
        datas.extend(collect_data_files("tesseract_robotics_viewer"))
    except Exception:            # noqa: BLE001
        pass


def unused_qt(dest):
    """Qt parts the studio never loads: QtWebEngine, multimedia and its ffmpeg, Designer, QML runtime files, PDF,
    translations, and Qt modules the studio does not import (it uses Core, Gui, Widgets, Qt3D)."""
    d = dest.replace("\\", "/").lower()
    if not d.startswith("pyside6"):
        return False
    key = ("webengine", "qtwebview", "designer", "avcodec", "avformat", "avutil", "swresample", "swscale", "multimedia",
           "qt6pdf", "pyside6/qml", "pyside6/translations", "pyside6/resources", "pyside6/metatypes", "quick3d",
           "3dquick", "virtualkeyboard", "charts", "datavisualization", "graphs", "location", "positioning",
           "sensors", "qt6test")
    return any(k in d for k in key)


datas[:] = [x for x in datas if not unused_qt(x[1] + "/" + os.path.basename(x[0]))]
binaries[:] = [x for x in binaries if not unused_qt(x[1] + "/" + os.path.basename(x[0]))]
hiddenimports[:] = [h for h in hiddenimports if not unused_qt(h.replace(".", "/"))]
hiddenimports += collect_submodules("lithocam")
hiddenimports += ["numpy"]

a = Analysis([os.path.join(here, "studio_entry.py")], pathex=[], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, hookspath=[], runtime_hooks=[],
             excludes=["tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
                       "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
                       "PySide6.QtDesigner", "PySide6.QtQuick3D", "pytest"],
             noarchive=False)
# the PyInstaller hooks add some Qt parts back (QtWebEngine, qml); drop them again
a.binaries = [x for x in a.binaries if not unused_qt(x[0])]
a.datas = [x for x in a.datas if not unused_qt(x[0])]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="lithocam-studio", console=True, upx=False,
          disable_windowed_traceback=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="lithocam-studio")
