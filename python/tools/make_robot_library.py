# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Write the robot library descriptors (python/src/lithocam/robotlib/descriptors/*.json) from SOURCES below.

    python python/tools/make_robot_library.py [--only id,id] [--check]

For each source: the repository tree at the pinned commit (GitHub API; set GITHUB_TOKEN to raise the rate limit),
the URDF at that commit, every mesh it names mapped to a file of the tree (size and git blob SHA-1 from the tree),
then everything else read from the URDF chain with lithocam's own code: joint limits, kinematic family and its
geometric parameters (lithocam.robotlib.kin_params), reach, home pose, the REP-199 base frame, collision coverage,
and the structural lint counts. Only the source, the licence facts (read from the package.xml and licence files of
the source on 2026-11-14, see the CATALOG in the workspace outputs) and the controller pairing are written here by
hand, plus the makers' axis data in robot_maker_data.py: where a maker document corrects a source joint limit, the
descriptor holds the maker value (the source value stays in maker_data.upstream_limits) and the home pose and reach
are computed with it. --check re-derives every descriptor and reports differences without writing. --offline takes
the pinned commits and file lists from the descriptors already written (no GitHub API calls).

Licence status rule: "permissive" when the package declares a permissive licence (package.xml or the repository's
licence file) and nothing restricts the meshes; "check licence" when the meshes carry a vendor licence, the
declarations are missing ("TODO") or they disagree in a way that restricts use. Missing licence texts are noted.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lithocam import robotlib  # noqa: E402
from lithocam.robotlib import lint as rlint  # noqa: E402
from lithocam.studio.kinematics import load_urdf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_maker_data  # noqa: E402

DATASET = "https://github.com/Daniella1/urdf_files_dataset"
DS_COMMIT = "81f4cdac42c3a51ba88833180db5bf3697988c87"
DS_NOTE = ("Daniella1/urdf_files_dataset (MIT for the collection; each bundle keeps its source licence; D. Tola and "
           "P. Corke, Understanding URDF: A Dataset and Analysis, arXiv:2308.00514)")
X = "urdf_files/ros-industrial/xacro_generated/"
R = "urdf_files/ros-industrial/"

# upstream repositories and their pinned commits (licence facts read at these commits)
UP = {
    "abb": ("https://github.com/ros-industrial/abb", "45f4769d82"),
    "kuka": ("https://github.com/ros-industrial/kuka_experimental", "8d9292b04a"),
    "fanuc": ("https://github.com/ros-industrial/fanuc", "d8f42bd735"),
    "motoman": ("https://github.com/ros-industrial/motoman", "846fbbc57c"),
    "staubli_x": ("https://github.com/ros-industrial/staubli_experimental", "256a71acea"),
    "staubli": ("https://github.com/ros-industrial/staubli", "367d92ec74"),
    "ur": ("https://github.com/ros-industrial/universal_robot", "39ad110d8f"),
}

LIC = {
    "abb": dict(spdx="Apache-2.0", status="permissive", package_xml="Apache-2.0",
                licence_file="LICENSE in the package (Apache-2.0)"),
    "kuka": dict(spdx="BSD-3-Clause OR Apache-2.0", status="permissive", package_xml="BSD",
                 licence_file="repository LICENSE: Apache-2.0",
                 note="package.xml says BSD, the repository licence file is Apache-2.0: both permissive; credit "
                      "ROS-Industrial kuka_experimental under both"),
    "kuka_iiwa": dict(spdx="Apache-2.0", status="permissive", package_xml="Apache 2.0",
                      licence_file="repository LICENSE: Apache-2.0"),
    "fanuc": dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD",
                  licence_file="repository LICENSE: BSD (3-clause text, TU Delft Robotics Institute)"),
    "motoman": dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD-3-Clause",
                    licence_file="none in the repository",
                    note="the licence is declared only in package.xml; ros-industrial/motoman has no licence text"),
    "staubli": dict(spdx="Apache-2.0", status="permissive", package_xml="Apache2.0",
                    licence_file="repository LICENSE: Apache-2.0"),
    "ur": dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD (ur_description)",
               licence_file="universal_robots/LICENSE (BSD)",
               mesh_notice="UR20/UR30/UR8 Long/UR15/UR18 meshes are under Universal Robots' Terms and Conditions for "
                           "Use of Graphical Documentation; the e-series meshes used here are not among them"),
}

RAPID = ["abb_rapid_irc5", "abb_rapid_irc5_simplified", "abb_rapid_irc5_clad", "abb_rapid_custom_prg"]
KRL = ["kuka_krc4", "kuka_krc4_dat", "kuka_krc4_config", "kuka_krc2", "kuka_krc2_dat", "kuka_krc2_dat_arc",
       "kuka_krc2_camrob", "kuka_krc2_camrob_avgspeed", "kuka_cnc", "kuka_custom", "rsi"]
URP = ["universal_robots", "universal_robots_script", "universal_robots_joints", "universal_robots_urp",
       "universal_robots_robotiq", "universal_robots_sync", "universal_robots_3d_printing"]
VAL3 = ["staubli_val3", "staubli_val3_inlinemove", "staubli_val3_simplified", "staubli_val3_xmove"]
CTRL = {
    "abb": dict(family="ABB IRC5 (RAPID)", posts=RAPID, native="rapid", default_post="abb_rapid_irc5"),
    "abb_s4c": dict(family="ABB S4C / IRC5 (RAPID)", posts=["abb_rapid_s4c"] + RAPID, native="rapid",
                    default_post="abb_rapid_s4c"),
    "kuka": dict(family="KUKA KR C4 / KR C2 (KRL)", posts=KRL, native="krl", default_post="kuka_krc4"),
    "iiwa": dict(family="KUKA Sunrise (iiwa, Java)", posts=["kuka_iiwa"], native=None, default_post="kuka_iiwa"),
    "fanuc": dict(family="FANUC R-30iA/R-30iB (TP/LS)", posts=["fanuc_r30ia", "fanuc_rj3"], native=None,
                  default_post="fanuc_r30ia"),
    "fanuc_old": dict(family="FANUC R-J3 (TP/LS)", posts=["fanuc_rj3", "fanuc_r30ia"], native=None,
                      default_post="fanuc_rj3"),
    "motoman": dict(family="Yaskawa Motoman (INFORM)", posts=["motoman"], native=None, default_post="motoman"),
    "staubli": dict(family="Staubli CS8/CS9 (VAL3)", posts=VAL3, native=None, default_post="staubli_val3"),
    "staubli_rx": dict(family="Staubli CS8 (VAL3), CS7 (V+ / S6)", posts=VAL3 + ["staubli_s6",
                                                                                "adept_staubli_vplus_custom"],
                       native=None, default_post="staubli_val3"),
    "ur": dict(family="Universal Robots (URScript)", posts=URP, native="urscript", default_post="universal_robots"),
    "meca": dict(family="Mecademic", posts=["mecademic"], native=None, default_post="mecademic"),
    "melfa": dict(family="Mitsubishi MELFA (MELFA-BASIC)", posts=["mitsubishi"], native=None,
                  default_post="mitsubishi"),
    "denso": dict(family="Denso RC8 (PacScript)", posts=["denso_rc8", "denso_pac"], native=None,
                  default_post="denso_rc8"),
    "aubo": dict(family="AUBO", posts=["aubo"], native=None, default_post="aubo"),
    "dobot": dict(family="Dobot (post written for the Dobot Magician; check before use on a CR arm)",
                  posts=["dobot"], native=None, default_post="dobot"),
    "hiwin": dict(family="HIWIN HRSS", posts=["hiwin_hrss"], native=None, default_post="hiwin_hrss"),
    "comau": dict(family="Comau C5G (PDL2)", posts=["comau_c5g", "comau_c5g_joints"], native=None,
                  default_post="comau_c5g"),
    "adept": dict(family="Adept SmartController (V+)", posts=["adept_vplus"], native=None, default_post="adept_vplus"),
    "precise": dict(family="Precise Automation (GPL)", posts=["precise"], native=None, default_post="precise"),
    "nachi": dict(family="Nachi FD / AX", posts=["nachi_ax_fd", "nachi_ax_fd_smooth", "otc"], native=None,
                  default_post="nachi_ax_fd"),
    "cpr": dict(family="Commonplace Robotics CPRog", posts=["cpr"], native=None, default_post="cpr"),
    "kawasaki": dict(family="Kawasaki E/F controller (AS)", posts=["kawasaki"], native=None, default_post="kawasaki"),
    "epson": dict(family="Epson RC+ (SPEL+)", posts=["epson_rc"], native=None, default_post="epson_rc"),
}


def S(id, name, maker, repo, commit, urdf, lic, ctrl, payload=None, payload_src="", upstream=None,
      origin="pre-generated by the source", notes=(), xacro=None):
    return dict(id=id, name=name, maker=maker, repo=repo, commit=commit, urdf=urdf, lic=lic, ctrl=ctrl,
                payload=payload, payload_src=payload_src, upstream=upstream,
                origin="expanded by lithocam" if xacro else origin, notes=list(notes), xacro=xacro)


def ds(id, name, maker, path, lic, ctrl, up, pkg, payload=None, payload_src="", notes=()):
    """A model from the Daniella1 dataset (URDFs xacro-generated by the dataset authors from ROS-Industrial)."""
    return S(id, name, maker, DATASET, DS_COMMIT, path, LIC[lic] if isinstance(lic, str) else lic, CTRL[ctrl],
             payload, payload_src, dict(repo=UP[up][0], commit=UP[up][1], package=pkg),
             "xacro-generated by the dataset authors" if "/xacro_generated/" in path else "pre-generated by the source",
             notes)


SOURCES = [
    # ---------------------------------------------------------------- ABB (ROS-Industrial abb, Apache-2.0)
    ds("abb_irb1200_5_90", "ABB IRB 1200-5/0.9", "ABB", X + "abb/abb_irb1200_support/urdf/irb1200_5_90.urdf", "abb",
       "abb", "abb", "abb_irb1200_support", 5, "ABB designation IRB 1200-5/0.9"),
    ds("abb_irb4600_40_255", "ABB IRB 4600-40/2.55", "ABB", X + "abb/abb_irb4600_support/urdf/irb4600_40_255.urdf",
       "abb", "abb", "abb", "abb_irb4600_support", 40, "ABB designation IRB 4600-40/2.55"),
    ds("abb_irb7600_150_350", "ABB IRB 7600-150/3.5", "ABB", X + "abb/abb_irb7600_support/urdf/irb7600_150_350.urdf",
       "abb", "abb", "abb", "abb_irb7600_support", 150, "ABB designation IRB 7600-150/3.50"),
    ds("abb_irb2400", "ABB IRB 2400", "ABB", R + "abb/abb_irb2400_support/urdf/irb2400.urdf", "abb", "abb_s4c",
       "abb", "abb_irb2400_support"),
    # ---------------------------------------------------------------- KUKA (ROS-Industrial kuka_experimental)
    ds("kuka_kr6_r900_sixx", "KUKA KR 6 R900 sixx (KR AGILUS)", "KUKA", X + "kuka/kuka_kr6_support/urdf/kr6r900sixx.urdf",
       "kuka", "kuka", "kuka", "kuka_kr6_support", 6, "KUKA designation KR 6"),
    ds("kuka_kr16_2", "KUKA KR 16-2", "KUKA", R + "kuka/kuka_kr16_support/urdf/kr16_2.urdf", "kuka", "kuka", "kuka",
       "kuka_kr16_support", 16, "KUKA designation KR 16"),
    ds("kuka_kr210_l150", "KUKA KR 210 L150", "KUKA", R + "kuka/kuka_kr210_support/urdf/kr210l150.urdf", "kuka", "kuka",
       "kuka", "kuka_kr210_support", 150, "KUKA designation KR 210 L150 (150 kg on the long arm)"),
    ds("kuka_lbr_iiwa_14_r820", "KUKA LBR iiwa 14 R820", "KUKA",
       R + "kuka/kuka_lbr_iiwa_support/urdf/lbr_iiwa_14_r820.urdf", "kuka_iiwa", "iiwa", "kuka",
       "kuka_lbr_iiwa_support", 14, "KUKA designation LBR iiwa 14"),
    # ---------------------------------------------------------------- FANUC (ROS-Industrial fanuc, BSD)
    ds("fanuc_lrmate200id", "FANUC LR Mate 200iD", "FANUC", X + "fanuc/fanuc_lrmate200id_support/urdf/lrmate200id.urdf",
       "fanuc", "fanuc", "fanuc", "fanuc_lrmate200id_support"),
    ds("fanuc_m20ia", "FANUC M-20iA", "FANUC", X + "fanuc/fanuc_m20ia_support/urdf/m20ia.urdf", "fanuc", "fanuc",
       "fanuc", "fanuc_m20ia_support", 20, "FANUC designation M-20iA"),
    ds("fanuc_r2000ic_165f", "FANUC R-2000iC/165F", "FANUC", X + "fanuc/fanuc_r2000ic_support/urdf/r2000ic165f.urdf",
       "fanuc", "fanuc", "fanuc", "fanuc_r2000ic_support", 165, "FANUC designation R-2000iC/165F"),
    ds("fanuc_crx10ia_l", "FANUC CRX-10iA/L", "FANUC", X + "fanuc/fanuc_crx10ia_support/urdf/crx10ial.urdf", "fanuc",
       "fanuc", "fanuc", "fanuc_crx10ia_support", 10, "FANUC designation CRX-10iA/L"),
    ds("fanuc_m6ib", "FANUC M-6iB", "FANUC", X + "fanuc/fanuc_m6ib_support/urdf/m6ib.urdf", "fanuc", "fanuc_old",
       "fanuc", "fanuc_m6ib_support", 6, "FANUC designation M-6iB"),
    # ---------------------------------------------------------------- Yaskawa Motoman (ROS-Industrial motoman)
    ds("motoman_mh5", "Yaskawa Motoman MH5", "Yaskawa Motoman", R + "motoman/motoman_mh5_support/urdf/mh5.urdf",
       "motoman", "motoman", "motoman", "motoman_mh5_support", 5, "Yaskawa designation MH5"),
    ds("motoman_sia20d", "Yaskawa Motoman SIA20D", "Yaskawa Motoman", R + "motoman/motoman_sia20d_support/urdf/sia20d.urdf",
       "motoman", "motoman", "motoman", "motoman_sia20d_support", 20, "Yaskawa designation SIA20D"),
    # ---------------------------------------------------------------- Staubli (ROS-Industrial staubli(_experimental))
    ds("staubli_tx2_60", "Staubli TX2-60", "Staubli", X + "staubli/staubli_tx2_60_support/urdf/tx2_60.urdf", "staubli",
       "staubli", "staubli_x", "staubli_tx2_60_support"),
    ds("staubli_tx90", "Staubli TX90", "Staubli", X + "staubli/staubli_tx90_support/urdf/tx90.urdf", "staubli",
       "staubli", "staubli_x", "staubli_tx90_support"),
    ds("staubli_rx160", "Staubli RX160", "Staubli", R + "staubli/staubli_rx160_support/urdf/rx160.urdf", "staubli",
       "staubli_rx", "staubli", "staubli_rx160_support"),
    # ---------------------------------------------------------------- Universal Robots (ur_description, BSD)
    ds("ur3e", "Universal Robots UR3e", "Universal Robots", X + "universal_robots/ur_description/urdf/ur3e.urdf", "ur",
       "ur", "ur", "ur_description", 3, "UR designation UR3e"),
    ds("ur5e", "Universal Robots UR5e", "Universal Robots", X + "universal_robots/ur_description/urdf/ur5e.urdf", "ur",
       "ur", "ur", "ur_description", 5, "UR designation UR5e"),
    ds("ur16e", "Universal Robots UR16e", "Universal Robots", X + "universal_robots/ur_description/urdf/ur16e.urdf",
       "ur", "ur", "ur", "ur_description", 16, "UR designation UR16e"),
    # ---------------------------------------------------------------- Mecademic (MATLAB robot library bundle)
    S("mecademic_meca500_r3", "Mecademic Meca500 R3", "Mecademic", DATASET, DS_COMMIT,
      "urdf_files/matlab/mecademic_description/urdf/meca500r3.urdf",
      dict(spdx="MIT", status="permissive", package_xml="none (MATLAB Robotics System Toolbox robot library bundle)",
           licence_file="urdf_files/matlab/mecademic_description/mecademic_description.rights: MIT, (c) 2019 Mecademic"),
      CTRL["meca"], notes=["bundle from the MathWorks Robotics System Toolbox Robot Library Data, as collected by the "
                           "dataset; licence from the bundle's .rights file"]),
    # ---------------------------------------------------------------- Mitsubishi (MELFA ROS 2 driver, Apache-2.0)
    S("melfa_rv4fr", "Mitsubishi MELFA RV-4FR", "Mitsubishi Electric",
      "https://github.com/MitsubishiElectric/melfa_ros2_driver", "72a0430e21",
      "melfa_description/urdf/rv4fr/rv4fr.urdf",
      dict(spdx="Apache-2.0", status="permissive", package_xml="Apache License 2.0",
           licence_file="repository LICENSE: Apache-2.0"), CTRL["melfa"], 4, "Mitsubishi designation RV-4F"),
    S("melfa_rv13frl", "Mitsubishi MELFA RV-13FRL", "Mitsubishi Electric",
      "https://github.com/MitsubishiElectric/melfa_ros2_driver", "72a0430e21",
      "melfa_description/urdf/rv13frl/rv13frl.urdf",
      dict(spdx="Apache-2.0", status="permissive", package_xml="Apache License 2.0",
           licence_file="repository LICENSE: Apache-2.0"), CTRL["melfa"], 13, "Mitsubishi designation RV-13F"),
    # ---------------------------------------------------------------- Denso (denso_robot_ros, MIT)
    S("denso_vs060", "Denso VS-060", "Denso", "https://github.com/DENSORobot/denso_robot_ros", "0bd656cde5",
      "denso_robot_descriptions/vs060_description/vs060.urdf",
      dict(spdx="MIT", status="permissive", package_xml="MIT", licence_file="repository LICENSE (MIT text)"),
      CTRL["denso"]),
    # ---------------------------------------------------------------- AUBO (aubo_robot, BSD-3-Clause)
    S("aubo_i5", "AUBO i5", "AUBO", "https://github.com/AuboRobot/aubo_robot", "32210c0b46",
      "aubo_robot/aubo_description/urdf/aubo_i5.urdf",
      dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD",
           licence_file="repository LICENSE: BSD-3-Clause"), CTRL["aubo"], 5, "AUBO designation i5"),
    # ---------------------------------------------------------------- Dobot (DOBOT_6Axis_ROS2_V4, MIT)
    S("dobot_cr5", "Dobot CR5", "Dobot", "https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4", "7807ef8fb3",
      "dobot_rviz/urdf/cr5_robot.urdf",
      dict(spdx="MIT", status="permissive", package_xml="TODO: License declaration (dobot_rviz)",
           licence_file="repository LICENSE: MIT",
           note="dobot_rviz's package.xml declares no licence; the repository's MIT licence is taken"),
      CTRL["dobot"], 5, "Dobot designation CR5"),
    # ---------------------------------------------------------------- HIWIN (hiwin_ros, BSD)
    S("hiwin_ra610_1476", "HIWIN RA610-1476", "HIWIN", "https://github.com/HIWINCorporation/hiwin_ros", "fb5d22a376",
      "hiwin_ra610_1476_moveit_config/config/gazebo_ra610_1476.urdf",
      dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD (hiwin_description, moveit config)",
           licence_file="none for these packages (driver packages carry Apache-2.0 texts)",
           note="the ROS 2 hiwin_description of the same maker is Apache-2.0 with a licence file"),
      CTRL["hiwin"]),
    # ---------------------------------------------------------------- Comau (CNR-STIIMA comau-experimental, MIT)
    S("comau_ns16hand", "Comau NS 16 hand", "Comau", "https://github.com/CNR-STIIMA-IRAS/comau-experimental",
      "35a4f1e510", "comau_robots/comau_ns16hand/comau_ns16hand_support/urdf/comau_ns16hand.urdf",
      dict(spdx="MIT", status="permissive", package_xml="MIT", licence_file="none in the repository",
           note="MIT declared in package.xml only; community package (CNR-STIIMA), not the maker's"),
      CTRL["comau"], 16, "Comau designation NS 16"),
    S("comau_nj220_foundry", "Comau NJ 220 Foundry", "Comau", "https://github.com/CNR-STIIMA-IRAS/comau-experimental",
      "35a4f1e510", "comau_robots/comau_nj220foundry/comau_nj220foundry_support/urdf/comau_nj220foundry.urdf",
      dict(spdx="MIT", status="permissive", package_xml="MIT", licence_file="none in the repository",
           note="MIT declared in package.xml only; community package (CNR-STIIMA), not the maker's"),
      CTRL["comau"], 220, "Comau designation NJ 220"),
    # ---------------------------------------------------------------- Adept (adept_experimental, BSD)
    S("adept_viper_s650", "Adept Viper s650", "Adept (Omron)", "https://github.com/drm0hr/adept_experimental",
      "7c0ff39c5e", "adept_s650_support/urdf/s650.urdf",
      dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD", licence_file="none in the repository",
           note="community package; BSD declared in package.xml only"), CTRL["adept"]),
    # ---------------------------------------------------------------- Precise (PF400, MIT)
    S("precise_pf400", "Precise Automation PF400 (standard, 400 mm Z)", "Precise Automation (Brooks)",
      "https://github.com/RoboDrop/pf400_description", "b30d833e38", "urdf/pf400_standard_400.urdf",
      dict(spdx="MIT", status="permissive", package_xml="MIT", licence_file="repository LICENSE: MIT",
           mesh_notice="meshes byte-identical to AD-SDL/pf400_module_ros (MIT, UChicago-Argonne); community "
                       "assets, not vendor CAD (NOTICE.md)"), CTRL["precise"]),
    # ---------------------------------------------------------------- Nachi (Nishida-Lab nachi_project, BSD)
    S("nachi_mz07", "Nachi MZ07", "Nachi", "https://github.com/Nishida-Lab/nachi_project", "1c8eb43969",
      "nachi_description/robots/mz07/urdf/mz07.urdf",
      dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD", licence_file="none in the repository",
           note="university lab package; BSD declared in package.xml only"), CTRL["nachi"], 7,
      "Nachi designation MZ07"),
    # ---------------------------------------------------------------- CPR (cpr_robot, BSD), xacro without macros
    S("cpr_mover6", "Commonplace Robotics Mover6", "Commonplace Robotics", "https://github.com/CPR-Robots/cpr_robot",
      "48f6c25e21", "robots/CPRMover6.urdf.xacro",
      dict(spdx="BSD-3-Clause", status="permissive", package_xml="BSD", licence_file="none in the repository",
           note="BSD declared in package.xml only"), CTRL["cpr"], xacro={"packages": {"cpr_robot": ""}}),
    # ---------------------------------------------------------------- Epson (epson-robot-ros2, Apache-2.0)
    S("epson_c8_c901s", "Epson C8-C901S", "Epson", "https://github.com/Epson-Robots/epson-robot-ros2", "7ead19a718",
      "epson_robot_description/models/C8-C901S/urdf/epson_robot.urdf.xacro",
      dict(spdx="Apache-2.0", status="permissive", package_xml="Apache-2.0",
           licence_file="repository LICENSE: Apache-2.0, NOTICE.txt"), CTRL["epson"],
      xacro={"packages": {"epson_robot_description": "epson_robot_description"}, "args": {"rb_model": "C8-C901S"}},
      notes=["every link mesh of the Epson models is a 500 084-byte STL (10 000 triangles): simplified shapes"]),
]
SOURCES[-1]["xacro_fetch"] = ["epson_robot_description/models/C8-C901S/"]
SOURCES += [
    # ---------------------------------------------------------------- Kawasaki (khi_robot: BSD code, KHI CAD meshes)
    S("kawasaki_rs007n", "Kawasaki RS007N", "Kawasaki", "https://github.com/Kawasaki-Robotics/khi_robot",
      "57200db576", "khi_rs_description/urdf/rs007n.urdf.xacro",
      dict(spdx="BSD-3-Clause (code); KHI CAD Data Disclaimer (meshes)", status="check licence",
           package_xml="BSD; 'KHI CAD license (mesh data, see readme)'",
           licence_file="repository LICENSE: BSD-3-Clause",
           mesh_notice="README: the STL files are based on KHI CAD data and the KHI CAD Data Disclaimer "
                       "(robotics.kawasaki.com/en1/products/CAD-disclaimer) applies to them",
           note="referencing the repository is allowed; the meshes are fetched only after the user accepts the "
                "KHI terms (allow_unclear)"), CTRL["kawasaki"], 7, "Kawasaki designation RS007",
      xacro={"packages": {"khi_rs_description": "khi_rs_description"}}),
]


# ---------------------------------------------------------------- GitHub access
def _api(url):
    h = {"User-Agent": "lithocam", "Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        return json.loads(r.read())


_trees, _commits = {}, {}


def full_commit(repo, sha):
    k = (repo, sha)
    if k not in _commits:
        o, n = repo.split("/")[-2:]
        _commits[k] = _api("https://api.github.com/repos/{}/{}/commits/{}".format(o, n, sha))["sha"]
    return _commits[k]


def tree(repo, commit):
    k = (repo, commit)
    if k not in _trees:
        cache = Path(tempfile.gettempdir()) / "lithocam_robotlib_trees"
        cache.mkdir(exist_ok=True)
        f = cache / "{}_{}.json".format(repo.split("/")[-1], commit)
        if f.is_file():
            t = json.loads(f.read_text(encoding="utf-8"))
        else:
            o, n = repo.split("/")[-2:]
            t = _api("https://api.github.com/repos/{}/{}/git/trees/{}?recursive=1".format(o, n, commit))
            if t.get("truncated"):
                raise RuntimeError("tree of {} truncated".format(repo))
            f.write_text(json.dumps(t), encoding="utf-8")
        _trees[k] = {e["path"]: e for e in t["tree"] if e["type"] == "blob"}
    return _trees[k]


def map_uri(uri, urdf_path, files):
    """Repository path of a mesh URI of the URDF at urdf_path."""
    if uri in files:                           # a $(find ...) path of an expanded xacro, made repository-relative
        return uri
    if uri.startswith("package://"):
        pkg, _, rest = uri[len("package://"):].partition("/")
        cands = [p for p in files if p.endswith("/" + pkg + "/" + rest) or p == pkg + "/" + rest]
        if not cands:
            cands = [p for p in files if p.endswith("/" + rest) or p == rest]
    else:
        base = urdf_path.rsplit("/", 1)[0]
        parts = []
        for seg in (base + "/" + uri).split("/"):
            if seg == "..":
                parts.pop()
            elif seg not in ("", "."):
                parts.append(seg)
        p = "/".join(parts)
        cands = [p] if p in files else []
    if not cands:
        return None
    pre = lambda p: len(os.path.commonprefix([p, urdf_path]))   # noqa: E731
    return max(cands, key=pre)


def build(src):
    repo = src["repo"]
    commit = full_commit(repo, src["commit"])
    files = tree(repo, commit)
    if src["urdf"] not in files:
        raise KeyError("{}: {} not in the tree".format(src["id"], src["urdf"]))
    entries = [{"path": src["urdf"], "size": files[src["urdf"]]["size"], "git_sha1": files[src["urdf"]]["sha"]}]
    if src.get("xacro"):
        # fetch the packages' xacro files, expand with lithocam's xacro subset, keep the files it read
        from lithocam.robotlib import xacro_lite
        xdir = Path(tempfile.mkdtemp())
        for pkg, folder in src["xacro"]["packages"].items():
            for p in files:
                pre = src.get("xacro_fetch") or [folder]
                if (not folder or p.startswith(folder + "/")) and p.endswith((".xacro", ".yaml")) and \
                        (".xacro" in p or "/config/" in p) and any(p.startswith(x) for x in pre):
                    (xdir / p).parent.mkdir(parents=True, exist_ok=True)
                    (xdir / p).write_bytes(robotlib.http_get(robotlib.raw_url(repo, commit, p)))
        text, used = xacro_lite.expand_with_files(
            xdir / src["urdf"], {k: xdir / v for k, v in src["xacro"]["packages"].items()}, src["xacro"].get("args"))
        for u in used:
            p = Path(u).resolve().relative_to(xdir.resolve()).as_posix()
            if p != src["urdf"]:
                entries.append({"path": p, "size": files[p]["size"], "git_sha1": files[p]["sha"]})
        text = text.replace(str(xdir).replace("\\", "/") + "/", "")
    else:
        text = robotlib.http_get(robotlib.raw_url(repo, commit, src["urdf"])).decode("utf-8", "replace")
    root = ET.fromstring(text)
    missing = []
    seen = {src["urdf"]}
    for m in root.iter("mesh"):
        uri = m.get("filename", "")
        p = map_uri(uri, src["urdf"], files)
        if p is None:
            missing.append(uri)
            continue
        if p not in seen:
            seen.add(p)
            entries.append({"path": p, "size": files[p]["size"], "git_sha1": files[p]["sha"], "uri": uri})
    # links, tip, base
    links = [l.get("name") for l in root.findall("link")]
    parent = {j.find("child").get("link"): (j.find("parent").get("link"), j.get("type")) for j in root.findall("joint")}

    def depth(l):
        n = 0
        while l in parent:
            n += parent[l][1] in ("revolute", "continuous", "prismatic")
            l = parent[l][0]
        return n
    tip = "tool0" if "tool0" in links else ("flange" if "flange" in links else max(links, key=depth))
    chain, l = [], tip
    while l in parent:
        chain.append(l)
        l = parent[l][0]
    chain.append(l)
    d = {"id": src["id"], "name": src["name"],
         "source": {"repo": repo, "commit": commit, "urdf": src["urdf"], "files": entries},
         "licence": dict(src["lic"]), "kinematics": {"tip_link": tip, "base_link": "base_link"}}
    tmp = Path(tempfile.mkdtemp())
    (tmp / "src").mkdir()
    norm = robotlib.normalise_urdf(d, text)
    (tmp / "r.urdf").write_text(norm, encoding="utf-8")
    tree_err = [f for f in rlint.lint_text(norm, check_meshes=False) if f.code in ("L-TREE", "U-E", "U-F")]
    if tree_err:                     # the studio loader walks the tree and would not end on a cycle
        raise ValueError("{}: {}".format(src["id"], [(f.code, f.where, f.message) for f in tree_err]))
    robot = load_urdf(tmp / "r.urdf", "tool0")
    act = robot.active
    base = "base_link" if "base_link" in chain else act[0].parent
    fam, _ = robotlib.ik_family(robot)
    lim = [{"name": j.name, "lower": round(j.lower, 9), "upper": round(j.upper, 9), "velocity": None} for j in act]
    for j in root.findall("joint"):
        for e in lim:
            if e["name"] == j.get("name") and j.find("limit") is not None and j.find("limit").get("velocity"):
                e["velocity"] = round(float(j.find("limit").get("velocity")), 6)
        if j.get("type") == "continuous" and j.get("name") in [e["name"] for e in lim]:
            src.setdefault("_cont", []).append(j.get("name"))
    lim_source = lim
    lim, maker = robot_maker_data.apply(src["id"], lim_source)
    if lim != lim_source:                # the maker's limits: home pose and reach are computed with them
        d["joint_limits"] = lim
        (tmp / "r.urdf").write_text(robotlib.normalise_urdf(d, text), encoding="utf-8")
        robot = load_urdf(tmp / "r.urdf", "tool0")
    home = robotlib.home_pose(robot, fam)
    vis = sum(1 for l in root.findall("link") if l.find("visual") is not None)
    col = sum(1 for l in root.findall("link") if l.find("collision") is not None)
    vfiles = {m.get("filename") for v in root.iter("visual") for m in v.iter("mesh")}
    cfiles = {m.get("filename") for v in root.iter("collision") for m in v.iter("mesh")}
    has_mesh_col = any(c.find(".//mesh") is not None for c in root.iter("collision"))
    sha = {e.get("uri"): e["git_sha1"] for e in entries if e.get("uri")}
    same = cfiles and {sha.get(u, u) for u in cfiles} <= {sha.get(u, u) for u in vfiles}
    meshes = "none" if not col else ("primitive" if not has_mesh_col else
                                      ("visual-as-collision" if same else "mesh"))
    fmts = sorted({Path(e["path"]).suffix.lower() for e in entries[1:]})
    findings = rlint.lint_text(text, check_meshes=False)
    cb = robotlib.controller_base(robot)
    notes = list(src["notes"])
    if missing:
        notes.append("mesh URIs with no file in the source tree: " + ", ".join(sorted(set(missing))))
    if src.get("_cont"):
        notes.append("continuous joints without limits in the source ({}): lithocam uses -180..180 deg; set the "
                     "controller's axis ranges before use".format(", ".join(src.pop("_cont"))))
    if tip != "tool0":
        notes.append("the source has no tool0; lithocam adds tool0 on '{}' with no offset".format(tip))
    out = {
        "schema": "lithocam.robot/1", "id": src["id"], "name": src["name"], "maker": src["maker"],
        "payload_kg": src["payload"], "payload_source": src["payload_src"] or "not in the designation; see the maker's "
                                                                               "datasheet",
        "reach_m": round(robotlib.reach(robot, fam), 4),
        "reach_source": "computed from the URDF: largest distance of the {} from axis 1 over the joint 2 and 3 ranges"
                        " of joint_limits".format({"opw": "wrist centre", "ur": "wrist 2/3 axis intersection"}.get(fam, "tool0 frame")),
        "dof": robot.dof,
        "source": {"repo": repo, "commit": commit, "urdf": src["urdf"], "urdf_origin": src["origin"],
                   "bytes": sum(e["size"] for e in entries), "files": entries},
        "licence": dict(src["lic"], redistribute=src["lic"]["status"] == "permissive"),
        "kinematics": {"family": fam, "base_link": base, "tip_link": tip, "tool0_added": tip != "tool0",
                       "joints": [j.name for j in act], "params": robotlib.kin_params(robot, fam),
                       "params_note": "geometric magnitudes at the URDF zero pose (robotlib.kin_params)" if fam != "generic"
                       else "no closed form: 7-axis, offset wrist or non-revolute chain",
                       "ik": {"opw": "closed form (lithocam.studio.analytic_ik, OPW class)",
                              "ur": "closed form (lithocam.studio.analytic_ik, UR class)"}.get(
                           fam, "damped least squares (lithocam.studio.kinematics.Robot.solve_pose_dls)")},
        "joint_limits": lim,
        "controller": dict(src["ctrl"]),
        "base_frame": {"convention": "URDF base_link at the mounting face (REP-199)" +
                                     ("; controller base frame = the URDF 'base' link" if cb else
                                      "; the source has no 'base' link: controller base frame not given"),
                       "controller_base_link": "base" if cb else None, "controller_base_in_urdf_base": cb},
        "home": home,
        "home_source": "computed by lithocam.robotlib.home_pose from the URDF chain (no maker home position)",
        "collision": {"meshes": meshes, "links_with_collision": col, "links_with_visual": vis, "formats": fmts},
        "lint": rlint.summary(findings),
        "validation": "kinematics checked",
        "maker_data": maker,
        "notes": notes,
    }
    if src.get("xacro"):
        out["source"]["xacro"] = src["xacro"]
    if src.get("upstream"):
        up = dict(src["upstream"])
        up["commit"] = full_commit(up["repo"], up["commit"])
        out["source"]["upstream"] = up
        out["source"]["dataset"] = DS_NOTE
    errs = robotlib.validate(out)
    if errs:
        raise ValueError("{}: {}".format(src["id"], errs))
    return out


def use_descriptors_for_github_api():
    """--offline: answer full_commit and tree from the descriptors already written (their full commits and file
    lists) instead of the GitHub API, which allows 60 calls an hour without a token. The URDF and xacro files are
    still read from raw.githubusercontent.com at the pinned commits, so every derived value is computed again."""
    global full_commit, tree
    commits, trees = {}, {}
    for src in SOURCES:
        f = robotlib.DESCRIPTORS / (src["id"] + ".json")
        if not f.is_file():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        s = d["source"]
        commits[(src["repo"], src["commit"])] = s["commit"]
        if src.get("upstream") and s.get("upstream"):
            commits[(src["upstream"]["repo"], src["upstream"]["commit"])] = s["upstream"]["commit"]
        t = trees.setdefault((s["repo"], s["commit"]), {})
        for e in s["files"]:
            t[e["path"]] = {"path": e["path"], "size": e["size"], "sha": e["git_sha1"], "type": "blob"}

    def full_commit(repo, sha):          # noqa: F811
        if len(sha) == 40:
            return sha
        return commits[(repo, sha)]

    def tree(repo, commit):              # noqa: F811
        return trees[(repo, commit)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--offline", action="store_true",
                    help="take commits and file lists from the existing descriptors, not the GitHub API")
    a = ap.parse_args(argv)
    only = set(filter(None, a.only.split(",")))
    robotlib.DESCRIPTORS.mkdir(exist_ok=True)
    if a.offline:
        use_descriptors_for_github_api()
    diff = 0
    for src in SOURCES:
        if only and src["id"] not in only:
            continue
        try:
            d = build(src)
        except Exception as e:  # noqa: BLE001  (one source failing does not stop the others)
            print("FAILED   {}: {}: {}".format(src["id"], type(e).__name__, str(e)[:300]))
            diff += 1
            continue
        f = robotlib.DESCRIPTORS / (d["id"] + ".json")
        text = json.dumps(d, indent=1, ensure_ascii=False) + "\n"
        if a.check:
            same = f.is_file() and f.read_text(encoding="utf-8") == text
            diff += not same
            print(("same     " if same else "DIFFERS  ") + d["id"])
            continue
        f.write_text(text, encoding="utf-8")
        print("{:24s} {:8s} dof {} reach {:.3f} m  files {:3d}  {:6.1f} MB  lint {}".format(
            d["id"], d["kinematics"]["family"], d["dof"], d["reach_m"], len(d["source"]["files"]),
            d["source"]["bytes"] / 1e6, d["lint"]))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
