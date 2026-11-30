# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cross-platform launcher for lithocam studio (Windows, Linux, macOS). docs/PLATFORMS.md.

    python -m lithocam.launcher [--check] [--core DIR] [--offscreen] [studio options...]
    lithocam-studio [...]                     the console script (pip install -e "python[studio]")
    ./lithocam-studio.sh  /  lithocam-studio.cmd   thin wrappers at the repo root (no install needed)

It finds the compiled core `_lithocam` (Windows .pyd, Linux and macOS .so; the file name must carry a suffix this
Python accepts, importlib.machinery.EXTENSION_SUFFIXES), sets LITHOCAM_CORE and PYTHONPATH for the studio and its
worker processes, prints the branch, commit and core path, checks PySide6 (with Qt3D) and numpy, then starts the
studio in this process. Every missing piece gets a message that says what to run.

    --check       print the diagnosis and exit (0 = ready, 2 = no usable core, 3 = a Python package is missing)
    --core DIR    use the core in DIR (or the module file DIR); overrides LITHOCAM_CORE
    --offscreen   QT_QPA_PLATFORM=offscreen (headless runs, CI, WSL without a display)

Every other argument goes to the studio unchanged (lithocam.studio.app.main: --robot, --smoke, --record, a station
.json). Only the standard library is imported before the studio starts.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EXIT_NO_CORE = 2
EXIT_NO_PACKAGE = 3

# Packages the studio needs, with the module that proves each is usable (Qt3D ships in PySide6-Addons).
STUDIO_MODULES = [("numpy", "numpy"), ("PySide6", "PySide6.QtWidgets"), ("PySide6 Qt3D (PySide6-Addons)",
                                                                        "PySide6.Qt3DExtras")]


def system() -> str:
    """'windows', 'linux', 'macos' or sys.platform for anything else (macOS follows the POSIX path)."""
    p = sys.platform
    if p in ("win32", "cygwin"):
        return "windows"
    if p.startswith("linux"):
        return "linux"
    if p == "darwin":
        return "macos"
    return p


def repo_root() -> Optional[Path]:
    """The source checkout this module runs from (<repo>/python/src/lithocam/launcher.py), or None when lithocam is
    installed elsewhere (site-packages, a frozen bundle)."""
    here = Path(__file__).resolve()
    root = here.parents[3] if len(here.parents) > 3 else None
    if root is not None and (root / "python" / "src" / "lithocam").is_dir() and (root / "bindings").is_dir():
        return root
    return None


def core_suffixes() -> List[str]:
    """Extension-module suffixes this interpreter imports, most specific first (e.g. '.cp312-win_amd64.pyd', '.pyd';
    '.cpython-310-x86_64-linux-gnu.so', '.abi3.so', '.so'; on macOS '.cpython-312-darwin.so', '.abi3.so', '.so')."""
    return list(importlib.machinery.EXTENSION_SUFFIXES)


def built_for(name: str) -> str:
    """The platform a _lithocam module file was built for, from its name (for the mismatch message)."""
    n = name.lower()
    if n.endswith(".pyd") or "win_amd64" in n or "win32" in n:
        return "Windows"
    if "darwin" in n:
        return "macOS"
    if "linux" in n:
        return "Linux"
    if n.endswith(".dylib"):
        return "macOS (a .dylib is not an importable Python module; the module must end in .so)"
    return "an unknown platform"


def search_dirs(root: Optional[Path], core_env: str = "") -> List[Path]:
    """Folders searched for the core, in order: LITHOCAM_CORE (a folder, or the module file itself), then the
    repo's build_py/Release (multi-config generators: Visual Studio, Xcode, Ninja Multi-Config) and build_py
    (single-config: Makefiles, Ninja). The same order as lithocam.studio.core."""
    out: List[Path] = []
    if core_env:
        p = Path(core_env).expanduser()
        out.append(p.parent if p.is_file() else p)
    if root is not None:
        out += [root / "build_py" / "Release", root / "build_py"]
    seen, uniq = set(), []
    for d in out:
        k = str(d)
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    return uniq


def find_core(dirs: List[Path], suffixes: Optional[List[str]] = None) -> Tuple[Optional[Path], List[str]]:
    """(module file, notes). The first _lithocam<suffix> with a suffix this Python accepts wins. A _lithocam file
    with another suffix is reported in the notes (built for another OS or another Python version)."""
    suffixes = suffixes if suffixes is not None else core_suffixes()
    notes: List[str] = []
    for d in dirs:
        if not d.is_dir():
            continue
        names = sorted(os.listdir(d))
        for s in suffixes:
            if "_lithocam" + s in names:
                return d / ("_lithocam" + s), notes
        for n in names:
            if n.startswith("_lithocam") and n.split(".")[0] == "_lithocam" and n != "_lithocam.py" and \
                    n.rsplit(".", 1)[-1] in ("pyd", "so", "dylib"):
                notes.append("{} is built for {} or for another Python; this Python ({}.{}, {}) imports "
                             "_lithocam{}".format(d / n, built_for(n), sys.version_info[0], sys.version_info[1],
                                                 system(), suffixes[0]))
    return None, notes


def installed_core() -> Optional[Path]:
    """An importable _lithocam outside the searched folders (pip-installed or bundled), else None."""
    for name in ("lithocam._lithocam", "_lithocam"):      # the module a wheel bundles, then a top-level one
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        if spec is not None and spec.origin:
            return Path(spec.origin)
    return None


def git_info(root: Optional[Path]) -> Tuple[str, str]:
    """(branch, short commit) of the checkout, or descriptive placeholders without git or outside a checkout."""
    if root is None:
        return "(installed package)", "-"
    try:
        def q(*a):
            r = subprocess.run(["git", "-C", str(root)] + list(a), capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else ""
        br, cm = q("rev-parse", "--abbrev-ref", "HEAD"), q("rev-parse", "--short", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return "(git not found)", "-"
    return (br or "(not a git checkout)"), (cm or "-")


def missing_modules(modules=STUDIO_MODULES) -> List[str]:
    out = []
    for label, mod in modules:
        try:
            ok = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError):
            ok = False
        if not ok:
            out.append(label)
    return out


def display_note(env: Dict[str, str]) -> Optional[str]:
    """Linux without a display server and without QT_QPA_PLATFORM: Qt would abort; say what to do."""
    if system() != "linux" or env.get("QT_QPA_PLATFORM"):
        return None
    if env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"):
        return None
    return ("no DISPLAY or WAYLAND_DISPLAY: start from a desktop session, or run headless with --offscreen "
            "(QT_QPA_PLATFORM=offscreen)")


def build_hint(root: Optional[Path]) -> str:
    src = str(root) if root is not None else "<lithocam checkout>"
    if system() == "windows":
        return ("  build it (Windows, a Visual Studio 2022 developer prompt):\n"
                "    \"{py}\" -m pip install nanobind\n"
                "    cmake -S \"{r}\\bindings\" -B \"{r}\\build_py\" -DPython_EXECUTABLE=\"{py}\"\n"
                "    cmake --build \"{r}\\build_py\" --config Release\n").format(py=sys.executable, r=src)
    return ("  build it ({os}):\n"
            "    \"{py}\" -m pip install nanobind\n"
            "    cmake -S \"{r}/bindings\" -B \"{r}/build_py\" -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=\"{py}\"\n"
            "    cmake --build \"{r}/build_py\" -j4\n").format(os="Linux" if system() == "linux" else "macOS",
                                                         py=sys.executable, r=src)


def diagnose(core_override: str = "", env: Optional[Dict[str, str]] = None) -> Dict[str, object]:
    """Everything the launcher prints, as data (tests call this)."""
    env = dict(os.environ) if env is None else env
    root = repo_root()
    core_env = core_override or env.get("LITHOCAM_CORE", "")
    dirs = search_dirs(root, core_env)
    bundled = None if core_env else installed_core()
    core, notes = (bundled, []) if bundled is not None and bundled.parent.name == "lithocam" else find_core(dirs)
    if core is None and not core_override:
        inst = installed_core()
        if inst is not None:
            core = inst
    branch, commit = git_info(root)
    return {"system": system(), "python": sys.executable, "python_version": sys.version.split()[0],
            "root": root, "branch": branch, "commit": commit, "core": core, "searched": dirs, "notes": notes,
            "missing": missing_modules(), "display": display_note(env), "suffixes": core_suffixes()}


def report(d: Dict[str, object], out=sys.stdout) -> int:
    """Prints the banner and any problem with its fix; returns the exit code (0 = ready)."""
    p = lambda *a: print(*a, file=out, flush=True)  # noqa: E731
    p("lithocam studio  branch {}  commit {}".format(d["branch"], d["commit"]))
    p("  system  {} ({})".format(d["system"], sys.platform))
    p("  python  {} ({})".format(d["python"], d["python_version"]))
    p("  repo    {}".format(d["root"] if d["root"] is not None else "(installed package)"))
    p("  core    {}".format(d["core"] if d["core"] is not None else "NOT FOUND"))
    code = 0
    if d["core"] is None:
        p("")
        p("lithocam: the compiled core _lithocam was not found.")
        for s in d["searched"]:
            p("  searched {}{}".format(s, "" if Path(s).is_dir() else "  (no such folder)"))
        for n in d["notes"]:
            p("  found    " + n)
        p("  this Python imports a module named _lithocam with one of: {}".format(", ".join(d["suffixes"])))
        p(build_hint(d["root"]).rstrip("\n"))
        p("  or point LITHOCAM_CORE (or --core) at the folder that holds the module.")
        code = EXIT_NO_CORE
    if d["missing"]:
        p("")
        p("lithocam: missing Python package(s): {}".format(", ".join(d["missing"])))
        if d["root"] is not None:
            p("  install into this Python:  \"{}\" -m pip install -e \"{}[studio]\"".format(
                d["python"], Path(d["root"], "python")))   # type: ignore[arg-type]
        else:
            p("  install into this Python:  \"{}\" -m pip install PySide6 numpy".format(d["python"]))
        code = code or EXIT_NO_PACKAGE
    if d["display"]:
        p("  note    " + str(d["display"]))
    return code


def prepare_env(d: Dict[str, object]) -> None:
    """What the old lithocam_studio_launch.cmd set: PYTHONPATH=<repo>/python/src and LITHOCAM_CORE, for this
    process and for the worker processes it starts (lithocam.worker.pool passes the environment on)."""
    core: Optional[Path] = d["core"]          # type: ignore[assignment]
    if core is not None and core.parent.name != "lithocam":      # a bundled core imports as lithocam._lithocam
        cdir = str(core.parent)
        os.environ["LITHOCAM_CORE"] = cdir
        if cdir not in sys.path:
            sys.path.insert(0, cdir)
    root: Optional[Path] = d["root"]          # type: ignore[assignment]
    if root is not None:
        src = str(root / "python" / "src")
        parts = [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]
        if src not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([src] + parts)
        if src not in sys.path:
            sys.path.insert(0, src)


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in args
    core_override = ""
    rest: List[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--check":
            pass
        elif a == "--offscreen":
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
        elif a == "--core" and i + 1 < len(args):
            core_override = str(Path(args[i + 1]).expanduser().resolve())
            i += 1
        elif a.startswith("--core="):
            core_override = str(Path(a.split("=", 1)[1]).expanduser().resolve())
        else:
            rest.append(a)
        i += 1
    d = diagnose(core_override)
    code = report(d)
    if code or check:
        return code
    prepare_env(d)
    # a small window with a status line first (PySide6 only), then the heavy imports: no blank screen at start
    from lithocam.studio.progress_ui import start_splash
    splash = start_splash(["lithocam-studio"] + rest)
    from lithocam.studio import app            # imports PySide6 and the core
    return int(app.main(["lithocam-studio"] + rest, splash=splash) or 0)


if __name__ == "__main__":
    # Run as a file (python python/src/lithocam/launcher.py): the package folder is sys.path[0]; replace it with
    # python/src so `lithocam` imports as a package and its modules cannot shadow anything.
    _here = str(Path(__file__).resolve().parent)
    sys.path[:] = [x for x in sys.path if str(Path(x or ".").resolve()) != _here]
    sys.path.insert(0, str(Path(_here).parent))
    sys.exit(main())
