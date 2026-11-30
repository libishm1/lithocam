# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Build the standalone studio from an installed lithocam wheel (run with the venv's Python).

    python packaging/build_app.py --out OUTDIR [--name lithocam-studio-0.1.0a2-win64]

1. PyInstaller one-folder build with packaging/lithocam_studio.spec -> OUTDIR/dist/lithocam-studio/
2. THIRD_PARTY/ inside that folder: licence texts of the parts that are bundled (see third_party_text below)
3. archive: .zip on Windows, .tar.gz on Linux (OUTDIR/<name>.zip or .tar.gz). The AppImage step is separate
   (packaging/make_appimage.sh) and wraps the same folder.
The venv must hold the wheel with the extras studio, ruled, brep (Windows: and robot) and pyinstaller."""
import argparse
import importlib.metadata as md
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# component, licence, where the source is, how it is bundled
COMPONENTS = [
    ("Qt 6 (PySide6, PySide6-Essentials, PySide6-Addons, shiboken6)", "LGPL-3.0-only (also offered under GPL-2.0/3.0 "
     "and a commercial licence)", "https://www.qt.io/download-open-source , https://pypi.org/project/PySide6/",
     "dynamic: the Qt and PySide6 shared libraries are separate files in the app folder and can be replaced by "
     "a build of the same Qt version"),
    ("OpenCascade Technology (inside cadquery-ocp, the OCP bindings)", "LGPL-2.1 with the OCCT exception; the OCP "
     "bindings are Apache-2.0", "https://dev.opencascade.org/ , https://github.com/CadQuery/OCP",
     "dynamic: OCP.*.pyd / .so and the OCCT shared libraries are separate files"),
    ("tesseract-robotics (Windows build only) and the libraries in tesseract_robotics.libs (Tesseract, OMPL, "
     "TrajOpt, Descartes, Bullet, FCL, Orocos KDL, qpOASES, Boost, Eigen, assimp, PCL, console_bridge, osqp, ruckig, ...)",
     "Apache-2.0 for the bindings and Tesseract; BSD-2/3, Boost, MIT, LGPL and others for the dependencies; "
     "each upstream project states its own terms", "https://github.com/tesseract-robotics/tesseract_python , "
     "https://github.com/tesseract-robotics/tesseract", "dynamic: DLLs in the app folder"),
    ("NumPy", "BSD-3-Clause and others (see numpy-LICENSE.txt)", "https://numpy.org/", "dynamic"),
    ("Python and the PyInstaller bootloader", "PSF-2.0; PyInstaller is GPL-2.0-or-later with the bootloader "
     "exception that allows any licence for the frozen program", "https://www.python.org/ , https://pyinstaller.org/",
     "the interpreter and standard library are in the app folder"),
    ("Robot meshes (cells/meshes in the lithocam package)", "ROS-Industrial abb and kuka_experimental: Apache-2.0; "
     "Universal_Robots_ROS2_Description: BSD-3-Clause", "see cells-meshes-NOTICE and the three LICENSE files here",
     "data files"),
]


def third_party_text(mode: str) -> str:
    lines = ["lithocam studio {}: third-party components in this app".format(mode), "",
             "lithocam itself is Apache-2.0 (LICENSE, NOTICE in this folder).", ""]
    for name, lic, src, how in COMPONENTS:
        if "tesseract" in name and mode.startswith("linux"):
            continue
        lines += [name, "  licence: " + lic, "  source:  " + src, "  linking: " + how, ""]
    lines += ["Qt and LGPL-3.0: the Qt libraries are used unmodified and are separate shared libraries. You may replace",
              "them with another build of the same Qt version. The LGPL-3.0 text is LGPL-3.0.txt in this folder.",
              "The corresponding Qt source is at https://download.qt.io/official_releases/qt/ (Qt 6.12 for PySide6 6.12).",
              "OpenCascade: source at https://github.com/Open-Cascade-SAS/OCCT (the version that cadquery-ocp wraps).",
              "  The LGPL-2.1 text and the Open CASCADE exception are OCCT-*.txt; LGPL-3.0.txt refers to GPL-3.0.txt.",
              ""]
    if not mode.startswith("linux"):
        lines += [
            "tesseract_libs/ covers every file of tesseract-robotics 0.35.0 (Windows, cp312): the 73 DLLs in",
            "_internal/tesseract_robotics.libs and the 18 .pyd modules. tesseract_libs/INVENTORY.csv lists each file with",
            "its project, version, SPDX licence, licence text and how the version was verified. The texts are the",
            "projects' own, taken from the tag or commit that the wheel was built from (build recipe:",
            "tesseract_python 0.35.0 .github/workflows/wheels.yml and dependencies.rosinstall; vcpkg release 2026.05.25",
            "for the DLLs with a vcpkg name). Two entries are marked UNRESOLVED in INVENTORY.csv: the SWIG version and",
            "the Microsoft Visual C++ runtime (not in the wheel).",
            "",
            "LGPL-2.1 code linked statically into the Tesseract DLLs (written offer):",
            "  Orocos KDL 1.5.3 (LGPL-2.1-or-later) is inside tesseract_kinematics, tesseract_kinematics_kdl,",
            "  tesseract_scene_graph, tesseract_state_solver_kdl and tesseract_time_parameterization_kdl.",
            "  Source: https://github.com/orocos/orocos_kinematics_dynamics (tag 1.5.3, folder orocos_kdl).",
            "  qpOASES (commit f23588b59762f45ca2fef4b5fc861363f86391e5, LGPL-2.1-or-later) is inside trajopt_sco.",
            "  Source: https://github.com/coin-or/qpOASES .",
            "  The complete source of the DLLs that contain them is public (Tesseract, TrajOpt and tesseract_python at",
            "  tag 0.35.0, https://github.com/tesseract-robotics). To change either library and relink, rebuild the",
            "  wheel with the recipe above and replace the DLLs in _internal/tesseract_robotics.libs; the app loads",
            "  them from there. Reverse engineering for debugging such changes is allowed (LGPL-2.1 section 6).",
            "  The LGPL-2.1 text is tesseract_libs/orocos-kdl-COPYING.txt and tesseract_libs/qpOASES-LICENSE.txt.",
            "No GPL-only code is in the wheel. Zstandard is used under its BSD-3-Clause option.", ""]
    if mode.startswith("linux"):
        lines += ["This Linux build has no Tesseract: robot planning is not available in it.", ""]
    return "\n".join(lines)


def make_third_party(app: Path, mode: str) -> None:
    tp = app / "THIRD_PARTY"
    tp.mkdir(exist_ok=True)
    (tp / "README.txt").write_text(third_party_text(mode), encoding="utf-8")
    for f in ("LGPL-3.0.txt", "GPL-3.0.txt", "OCCT-LICENSE_LGPL_21.txt", "OCCT-OCCT_LGPL_EXCEPTION.txt"):
        shutil.copy2(HERE / "third_party" / f, tp / f)
    if mode == "windows":      # licences of the libraries in the Tesseract wheel and of the code linked into them
        shutil.copytree(HERE / "third_party" / "tesseract_libs", tp / "tesseract_libs", dirs_exist_ok=True)
    shutil.copy2(REPO / "LICENSE", tp / "LICENSE-lithocam")
    shutil.copy2(REPO / "NOTICE", tp / "NOTICE-lithocam")
    shutil.copy2(REPO / "cells" / "meshes" / "NOTICE", tp / "cells-meshes-NOTICE")
    for d in ("irb6700", "kr120", "ur10e"):
        shutil.copy2(REPO / "cells" / "meshes" / d / "LICENSE", tp / "cells-meshes-{}-LICENSE".format(d))
    nd = REPO / "cells" / "meshes" / "irb6700" / "NOTICE"
    if nd.is_file():
        shutil.copy2(nd, tp / "cells-meshes-irb6700-NOTICE")
    # licence files that the installed distributions carry (cadquery-ocp keeps its LICENSE in the package folder)
    import importlib.util
    spec = importlib.util.find_spec("cadquery_ocp")
    for d in (list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []):
        if (Path(d) / "LICENSE").is_file():
            shutil.copy2(Path(d) / "LICENSE", tp / "cadquery-ocp-LICENSE")
    try:
        dist = md.distribution("numpy")
        for f in dist.files or []:
            if f.name == "LICENSE.txt":
                shutil.copy2(str(dist.locate_file(f)), tp / "numpy-LICENSE.txt")
    except md.PackageNotFoundError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    work, dist = out / "work", out / "dist"
    for p in (work, dist):
        shutil.rmtree(p, ignore_errors=True)
    r = subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(dist), "--workpath",
                        str(work), str(HERE / "lithocam_studio.spec")])
    if r.returncode:
        return r.returncode
    app = dist / "lithocam-studio"
    mode = "windows" if sys.platform == "win32" else "linux"
    make_third_party(app, mode)
    name = a.name or "lithocam-studio-{}".format(md.version("lithocam"))
    if sys.platform == "win32":
        arc = out / (name + ".zip")
        with zipfile.ZipFile(arc, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(app.rglob("*")):
                if f.is_file():
                    z.write(f, Path(name) / f.relative_to(app))
    else:
        arc = out / (name + ".tar.gz")
        with tarfile.open(arc, "w:gz") as t:
            t.add(app, arcname=name)
    print("built", arc, arc.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
