# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Registry of plug-in posts: discovery by dialect name, grouped by maker, with metadata.

Sources, in this order (a later source with the same name replaces an earlier one):
  1. vendor/: the posts of ros-industrial-attic/robodk_postprocessors (Apache-2.0, commit VENDOR_COMMIT, see
     vendor/NOTICE). Dialect name = the file name in lower case ("Fanuc_R30iA.py" -> "fanuc_r30ia").
  2. folders in the LITHOCAM_POSTS environment variable (os.pathsep separated): every *.py with a RobotPost class.
  3. Python packages with an entry point in the group "lithocam.posts": name = dialect, value = a module whose file
     has a RobotPost class (the file is loaded by the sandbox in adapter.py, not imported).
A file may declare its metadata in a literal `LITHOCAM_POST_INFO = {"maker": .., "controller": .., "licence": ..,
"native": .., "capabilities": {..}}`; it is read with ast.literal_eval, never executed.

Validation level: "parsed" when lithocam has a read-back parser for the post's output (parsers.py) and the round
trip of the conformance fixture passes (tests/test_posts_compat.py); every other post is "generated only" and must
be checked on the controller's simulator before use.
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

VENDOR = Path(__file__).resolve().parent / "vendor"
VENDOR_REPO = "https://github.com/ros-industrial-attic/robodk_postprocessors"
VENDOR_COMMIT = "d7e6c1c07758d67d2906cfd638049bdff88cca72"
VENDOR_LICENCE = "Apache-2.0"

# file-name prefix -> maker, longest prefix first
MAKERS = [("Universal_Robots", "Universal Robots"), ("ABB_", "ABB"), ("Adept_Staubli", "Adept"), ("Adept", "Adept"),
          ("Allen_Bradley", "Allen-Bradley"), ("AUBO", "AUBO"), ("CLOOS", "CLOOS"), ("Comau", "Comau"),
          ("CPR", "Commonplace Robotics"), ("Denso", "Denso"), ("Dobot", "Dobot"), ("Epson", "Epson"),
          ("Fanuc", "Fanuc"), ("GCode", "G-code (CNC)"), ("GSK", "GSK"), ("HIWIN", "HIWIN"), ("KAIRO", "KEBA"),
          ("Kawasaki", "Kawasaki"), ("KUKA", "KUKA"), ("MARS", "MARS"), ("Mecademic", "Mecademic"),
          ("Mitsubishi", "Mitsubishi"), ("Motoman", "Yaskawa"), ("Nachi", "Nachi"), ("OTC", "Daihen OTC"),
          ("Panasonic", "Panasonic"), ("Precise", "Precise Automation"), ("RSI", "RSI"),
          ("Siemens", "Siemens (CNC)"), ("Staubli", "Staubli"), ("Toshiba", "Toshiba"), ("Yamaha", "Yamaha")]

# controller and language, by file stem (factual names of the target controllers)
CONTROLLERS = {
    "ABB_RAPID_IRC5": "ABB IRC5, RAPID", "ABB_RAPID_IRC5_Simplified": "ABB IRC5, RAPID (simplified)",
    "ABB_RAPID_IRC5_clad": "ABB IRC5, RAPID with cladding calls", "ABB_RAPID_S4C": "ABB S4C, RAPID",
    "ABB_RAPID_custom_PRG": "ABB, RAPID .prg", "Adept_Vplus": "Adept SmartController, V+",
    "Adept_Staubli_Vplus_custom": "Adept or Staubli CS7, V+", "Allen_Bradley_Logix5000": "Allen-Bradley Logix5000",
    "AUBO": "AUBO", "CLOOS": "CLOOS", "Comau_C5G": "Comau C5G, PDL2", "Comau_C5G_Joints": "Comau C5G, PDL2 joints",
    "CPR": "CPR robots, XML", "Denso_PAC": "Denso, PAC", "Denso_RC8": "Denso RC8, PacScript",
    "Dobot": "Dobot Magician, Python", "Epson_RC": "Epson RC, SPEL+", "Fanuc_R30iA": "Fanuc R-30iA, TP (LS)",
    "Fanuc_RJ3": "Fanuc R-J3, TP (LS)", "GCode_A3200": "Aerotech A3200 G-code", "GCode_BnR": "B&R G-code",
    "GCode_NCP": "NCP G-code", "GSK": "GSK", "HIWIN_HRSS": "HIWIN HRSS", "KAIRO": "KEBA KAIRO",
    "Kawasaki": "Kawasaki, AS", "KUKA_CNC": "KUKA.CNC, G-code", "KUKA_IIWA": "KUKA Sunrise (iiwa), Java",
    "KUKA_KRC2": "KUKA KRC2, KRL", "KUKA_KRC2_DAT": "KUKA KRC2, KRL with .dat",
    "KUKA_KRC2_DAT_Arc": "KUKA KRC2, KRL with .dat and arc welding", "KUKA_KRC2_CamRob": "KUKA KRC2, CamRob",
    "KUKA_KRC2_CamRob_AvgSpeed": "KUKA KRC2, CamRob with average speed", "KUKA_KRC4": "KUKA KRC4, KRL",
    "KUKA_KRC4_DAT": "KUKA KRC4, KRL with .dat", "KUKA_KRC4_Config": "KUKA KRC4, KRL with Status and Turn",
    "KUKA_custom": "KUKA, KRL", "MARS": "MARS", "Mecademic": "Mecademic, Python", "Mitsubishi": "Mitsubishi, MELFA",
    "Mitsubishi_Movemaster_EX": "Mitsubishi Movemaster EX", "Motoman": "Yaskawa Motoman, INFORM (JBI)",
    "Nachi_AX_FD": "Nachi AX/FD", "Nachi_AX_FD_Smooth": "Nachi AX/FD (smooth)", "OTC": "Daihen OTC",
    "Panasonic": "Panasonic", "Precise": "Precise Automation, GPL", "RSI": "RSI controllers",
    "Siemens_Sinumerik": "Siemens Sinumerik, G-code (mm)", "Siemens_Sinumerik_Inch": "Siemens Sinumerik, G-code (inch)",
    "Siemens_840D_PKM": "Siemens 840D PKM, G-code", "Staubli_VAL3": "Staubli CS8/CS9, VAL3",
    "Staubli_VAL3_simplified": "Staubli CS8/CS9, VAL3 (simplified)", "Staubli_VAL3_InlineMove": "Staubli, VAL3 inline",
    "Staubli_VAL3_XMOVE": "Staubli, VAL3 with external axes", "Staubli_S6": "Staubli CS8 (S6), VAL3",
    "Toshiba": "Toshiba SCARA", "Universal_Robots": "Universal Robots, URScript",
    "Universal_Robots_SCRIPT": "Universal Robots, URScript", "Universal_Robots_joints": "Universal Robots, URScript joints",
    "Universal_Robots_RobotiQ": "Universal Robots, URScript with Robotiq gripper",
    "Universal_Robots_3D_Printing": "Universal Robots, URScript for 3D printing",
    "Universal_Robots_Sync": "Universal Robots, URScript (sync)", "Universal_Robots_URP": "Universal Robots, URP and URScript",
    "Yamaha": "Yamaha"}

# the lithocam native dialect whose robots and cell I/O definitions a post shares (same language, same controller
# generation); a studio station offers the posts of its native dialect
NATIVE = {"urscript": ["Universal_Robots", "Universal_Robots_SCRIPT", "Universal_Robots_joints",
                       "Universal_Robots_RobotiQ", "Universal_Robots_3D_Printing", "Universal_Robots_Sync",
                       "Universal_Robots_URP"],
          "krl": ["KUKA_KRC2", "KUKA_KRC2_DAT", "KUKA_KRC2_DAT_Arc", "KUKA_KRC4", "KUKA_KRC4_DAT", "KUKA_KRC4_Config",
                  "KUKA_custom"],
          "rapid": ["ABB_RAPID_IRC5", "ABB_RAPID_IRC5_Simplified", "ABB_RAPID_IRC5_clad", "ABB_RAPID_custom_PRG"]}
_NATIVE_OF = {stem: d for d, stems in NATIVE.items() for stem in stems}

# read-back parsers (parsers.py) by dialect name; a post listed here is "parsed" (the conformance suite checks the
# round trip), every other post is "generated only"
# kuka_custom is left out on purpose: its LIN targets swap A and C (the round trip fails by 178 deg)
PARSERS = {"universal_robots": "urscript", "universal_robots_script": "urscript",
           "universal_robots_joints": "urscript", "universal_robots_robotiq": "urscript",
           "kuka_krc2": "krl", "kuka_krc2_dat": "krl", "kuka_krc2_dat_arc": "krl", "kuka_krc4": "krl",
           "kuka_krc4_config": "krl", "kuka_krc4_dat": "krl",
           "abb_rapid_irc5": "rapid", "abb_rapid_irc5_simplified": "rapid", "abb_rapid_custom_prg": "rapid",
           "abb_rapid_s4c": "rapid", "fanuc_r30ia": "fanuc_ls", "fanuc_rj3": "fanuc_ls", "motoman": "inform",
           "staubli_val3": "val3"}


# vendored posts that write a seventh joint (the turntable E1) into their targets, measured by the conformance
# suite (tests/test_posts_compat.py checks each); the others refuse records with E1
EXTERNAL_AXES = {"abb_rapid_custom_prg", "abb_rapid_irc5", "abb_rapid_irc5_clad", "abb_rapid_irc5_simplified",
                 "abb_rapid_s4c", "comau_c5g", "comau_c5g_joints", "denso_pac", "fanuc_r30ia", "fanuc_rj3",
                 "gcode_bnr", "hiwin_hrss", "kuka_cnc", "kuka_custom", "kuka_krc2", "kuka_krc2_camrob",
                 "kuka_krc2_camrob_avgspeed", "kuka_krc2_dat", "kuka_krc2_dat_arc", "kuka_krc4", "kuka_krc4_config",
                 "kuka_krc4_dat", "siemens_840d_pkm", "siemens_sinumerik", "siemens_sinumerik_inch"}


@dataclass
class PostInfo:
    name: str                       # dialect name, e.g. "fanuc_r30ia"
    path: Path
    maker: str
    controller: str
    licence: str
    source: str                     # where the file comes from
    native: Optional[str] = None    # lithocam native dialect of the same family (urscript, krl, rapid)
    extension: str = ""
    capabilities: Dict[str, bool] = field(default_factory=dict)
    parser: Optional[str] = None

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def file(self) -> str:
        return self.path.name

    @property
    def generation(self) -> Optional[str]:
        """The KUKA controller generation this post is written for (KR C2, KR C4), None when it names none."""
        return _GENERATION_OF.get(self.name)

    @property
    def validation(self) -> str:
        return "parsed" if self.parser else "generated only"

    def label(self) -> str:
        return "{} ({})".format(self.controller, "parsed" if self.parser else "generated only")

    def to_dict(self) -> Dict[str, object]:
        return {"name": self.name, "file": self.file, "maker": self.maker, "controller": self.controller,
                "licence": self.licence, "source": self.source, "native": self.native, "extension": self.extension,
                "capabilities": dict(self.capabilities), "parser": self.parser, "validation": self.validation}


def _method(src: str, name: str) -> str:
    m = re.search(r"\n    def {}\(.*?(?=\n    def |\n# |\nclass |\ndef |\Z)".format(name), src, re.S)
    return m.group(0) if m else ""


def _not_done(body: str) -> bool:
    """A method that only logs that it is not supported."""
    code = [ln.strip() for ln in body.splitlines()[1:] if ln.strip() and not ln.strip().startswith(("#", '"""'))]
    return not body or all("addlog" in ln or ln == "pass" for ln in code)


def capabilities(src: str) -> Dict[str, bool]:
    """Capabilities read from the post's source: circular moves, external axes, digital I/O, a program stop."""
    pause = _method(src, "Pause")
    message = _method(src, "RunMessage")
    return {"circular": not _not_done(_method(src, "MoveC")),
            "external_axes": bool(re.search(r"AXES_TURNTABLE|AXES_TRACK|njoints|nAxes\s*>\s*6|joints\[6|"
                                            r"len\(joints\)\s*>\s*6|range\(6\s*,\s*(?:len\(joints\)|self\.nAxes)",
                                            src)),
            "io": not _not_done(_method(src, "setDO")) and not _not_done(_method(src, "waitDI")),
            "stop": bool(re.search(r"time_ms\s*<=?\s*0", pause)),
            # URScript: the operator message is a blocking popup, and the post's Pause(-1) is halt(), which ends
            # the program; an operator stop is the message alone
            "stop_message": "blocking=True" in message and "halt()" in pause,
            # joint targets in encoder pulses: the post needs the robot's pulses per degree
            "needs_pulses": "PULSES_X_DEG[" in src}


def _declared(src: str) -> Dict[str, object]:
    m = re.search(r"^LITHOCAM_POST_INFO\s*=\s*(\{.*?\n\})", src, re.S | re.M)
    if not m:
        return {}
    try:
        d = ast.literal_eval(m.group(1))
        return d if isinstance(d, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def _maker(stem: str) -> str:
    for p, m in MAKERS:
        if stem.startswith(p):
            return m
    return "Other"


def _info(path: Path, source: str, licence: str, name: Optional[str] = None) -> Optional[PostInfo]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not re.search(r"^class RobotPost\b", src, re.M):
        return None
    decl = _declared(src)
    stem = path.stem
    name = (name or stem).lower()
    ext = re.search(r"PROG_EXT\s*=\s*['\"](\w+)['\"]", src)
    caps = capabilities(src)
    if source == "vendor":
        caps["external_axes"] = name in EXTERNAL_AXES
    caps.update({k: bool(v) for k, v in dict(decl.get("capabilities") or {}).items()})
    return PostInfo(name=name, path=path, maker=str(decl.get("maker") or _maker(stem)),
                    controller=str(decl.get("controller") or CONTROLLERS.get(stem, stem)),
                    licence=str(decl.get("licence") or licence), source=source,
                    native=decl.get("native") or (_NATIVE_OF.get(stem) if source == "vendor" else None),
                    extension=ext.group(1) if ext else "", capabilities=caps,
                    parser=PARSERS.get(name) if source == "vendor" else decl.get("parser"))


_CACHE: Dict[str, PostInfo] = {}


def discover(refresh: bool = False) -> Dict[str, PostInfo]:
    """All plug-in posts by dialect name."""
    if _CACHE and not refresh:
        return _CACHE
    found: Dict[str, PostInfo] = {}
    for p in sorted(VENDOR.glob("*.py")):
        if p.name == "robodk.py":
            continue
        i = _info(p, "vendor", VENDOR_LICENCE)
        if i is not None:
            found[i.name] = i
    for folder in filter(None, os.environ.get("LITHOCAM_POSTS", "").split(os.pathsep)):
        for p in sorted(Path(folder).glob("*.py")):
            i = _info(p, "folder {}".format(folder), "see the file")
            if i is not None:
                found[i.name] = i
    try:
        from importlib.metadata import entry_points
        eps = entry_points()
        group = eps.select(group="lithocam.posts") if hasattr(eps, "select") else eps.get("lithocam.posts", [])
        import importlib.util
        for ep in group:
            spec = importlib.util.find_spec(ep.value.split(":")[0])
            if spec is not None and spec.origin:
                i = _info(Path(spec.origin), "entry point {}".format(ep.value), "see the package", ep.name)
                if i is not None:
                    found[i.name] = i
    except Exception:   # a broken third-party entry point must not hide the vendored posts
        pass
    _CACHE.clear()
    _CACHE.update(found)
    return _CACHE


def names() -> List[str]:
    return sorted(discover())


def get(name: str) -> PostInfo:
    d = discover()
    if name not in d:
        raise ValueError("unknown plug-in post '{}'; known: {}".format(name, ", ".join(sorted(d))))
    return d[name]


def by_maker() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for n, i in sorted(discover().items()):
        out.setdefault(i.maker, []).append(n)
    return dict(sorted(out.items()))


def for_native(dialect: str) -> List[str]:
    """Plug-in posts that write programs for the controller family of a lithocam native dialect."""
    return [n for n, i in sorted(discover().items()) if i.native == dialect]


# ---------------------------------------------------------------- controller generations (H5, 2026-11-16)
# The vendored KUKA posts by controller generation (the file stems say it: KUKA_KRC2*, KUKA_KRC4*). kuka_custom,
# kuka_cnc and kuka_iiwa name no generation. The chosen generation of a station (lithocam.controller) selects the
# family; "src" is the plain .src post, "dat" the .src with a .dat file, "arc" with arc welding calls (KR C2 only),
# "config" with Status and Turn (KR C4 only). All of them stay as generated by the open posts: read back by lithocam
# where a parser exists (validation "parsed"), never checked on a controller or simulator.
GENERATION_POSTS = {"KR C2": {"src": "kuka_krc2", "dat": "kuka_krc2_dat", "arc": "kuka_krc2_dat_arc"},
                    "KR C4": {"src": "kuka_krc4", "dat": "kuka_krc4_dat", "config": "kuka_krc4_config"}}
_GENERATION_OF = {n: g for g, fam in GENERATION_POSTS.items() for n in fam.values()}
_GENERATION_OF.update({"kuka_krc2_camrob": "KR C2", "kuka_krc2_camrob_avgspeed": "KR C2"})


def generation_of(name: str) -> Optional[str]:
    """The KUKA controller generation a plug-in post is written for ("KR C2", "KR C4"), None when it names none."""
    return _GENERATION_OF.get(name)


def post_for_generation(generation: str, variant: str = "src") -> str:
    """The plug-in post of a controller generation: variant "src" (plain), "dat", "arc" (KR C2) or "config" (KR C4).
    A generation without a vendored post (KR C5) raises ValueError: no post is sourced for it."""
    fam = GENERATION_POSTS.get(generation)
    if fam is None:
        raise ValueError("no plug-in post is sourced for the KUKA controller generation {!r}; known: {}".format(
            generation, ", ".join(GENERATION_POSTS)))
    if variant not in fam:
        raise ValueError("the {} family has no variant {!r}; known: {}".format(generation, variant, ", ".join(fam)))
    return fam[variant]


def for_generation(dialect: str, generation: Optional[str]) -> List[str]:
    """Plug-in posts of a native dialect offered for a station's generation: those of that generation and those that
    name none (kuka_custom ...). Without a generation every post of the dialect (the user has not chosen yet)."""
    if generation is None:
        return for_native(dialect)
    return [n for n in for_native(dialect) if generation_of(n) in (None, generation)]
