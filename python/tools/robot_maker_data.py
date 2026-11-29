# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The makers' published axis data for the robot library, checked 2026-11-24 (docs/ROBOT_DATA.md).

make_robot_library.py writes each descriptor's joint limits from its source URDF, then applies MAKER[id] here:

- `limits`: values that differ from the source and were read from a maker document on disk, in the URDF's own
  joint convention (degrees, deg/s; a prismatic joint in metres). Only the named fields change. The source values
  stay in the descriptor as maker_data.upstream_limits.
- the record written to the descriptor as `maker_data`: status ("verified", "verified in part", "not verified"),
  the variant the documents cover, the documents (title, number, revision, date, page, URL), per-axis notes for
  anything not verified, and maker cable or dress pack options that reduce a range.

Rules (owner brief, 2026-11-25): a value changes only to a number read from a maker document on disk; a range
changes only where the joint convention (direction and zero) of the URDF and the maker is established; a maker
option is not the default; no range is widened and no speed raised on a document for another variant. A maker
value that is unlimited or many turns is not stored: the finite source value (at most +-360 deg) stays and the
maker statement is in the notes.
"""
from __future__ import annotations

import copy
import math

DATE_CHECKED = "2026-11-24"


def doc(title, number, revision, date, page, url, host=""):
    d = dict(title=title, number=number, revision=revision, date=date, page=page, url=url)
    if host:
        d["host"] = host
    return d


NONE = "none printed"

# ---------------------------------------------------------------- documents
K2016 = doc("KUKA Robotik Typenuebersicht / Produktpalette, axis data table (DE)", "RR/DE/10/0416", "Edition April 2016",
            "2016-04", "PDF page 3 of 4, 'Achsendaten': 'Bereich' and 'Geschwindigkeit bei Nenn-Traglast'",
            "https://wtp.hoechsmann.com/de/lexikon/pdf/kuk_katalog_2016.pdf", "KUKA distributor (Hoechsmann)")
K2011 = doc("KUKA Typenuebersicht, axis data table (DE)", "0003/DE/3/0311", "03/2011", "2011-03",
            "PDF page 6, column 'KR 210-2 Serie 2000', third payload row (150 kg)",
            "https://wtp.hoechsmann.com/cz/lexikon/pdf/kuk_kr_2011_de.pdf", "KUKA distributor (Hoechsmann)")
PF0022 = doc("KUKA KR 210-2, 2000 Series brochure", "PF0022/E/1/0709", "1", "2009-07",
             "PDF page 3 of 4, 'Axis data': Range (software) and Speed with rated payload, column 150 kg (KR 210 L150-2)",
             "not recorded (copy supplied by the owner)")
KAGILUS = doc("KR AGILUS sixx, With W and C Variants, Specification", "Spez KR AGILUS sixx V12", "V12", "2015-03-26",
              "section 4.2 'Axis data, KR 6 sixx', p. 16",
              "https://technologie.fsv.cvut.cz/aitom/podklady/vr/files/2/1-ff325a862fc7445d3941096e5214e79e.pdf",
              "third-party course files (Czech Technical University)")
KIIWA = doc("LBR iiwa 14 R820 data sheet", "0000-246-833", "V1.2", "2022-06-01", "page 1, axis data (A1 to A7)",
            "not recorded (copy from the KUKA download centre, supplied by the owner)")
IRB1200 = doc("IRB 1200 datasheet", "9AKK106103A6066", NONE, "2022-03-08 (file name)", "page 2, 'Movement' table",
              "https://library.e.abb.com/public/a2343909f52f463794af0380c8525df7/IRB1200%20datasheet_220308.pdf", "ABB")
IRB2400 = doc("IRB 2400 Industrieroboter, Datenblatt (DE)", "PR10034 DE_D", "D", "2019-09",
              "page 2, 'Arbeitsbereich / Max. Achsgeschwindigkeit'",
              "https://library.e.abb.com/public/9e11a4b27dfe4ac49141fe98425d4eff/Datenblatt_IRB2400_lowres.pdf", "ABB")
IRB4600 = doc("IRB 4600 industrial robot datasheet", "ROB0109 EN_F", "F", "2010-11", "page 2, 'Movement' table",
              "https://library.e.abb.com/public/e8aea76a73a738e1c1257b130057a58c/ROB0109EN_F%20LR.pdf", "ABB")
IRB7600 = doc("Product specification IRB 7600", "3HAC023934-001", "AK", "2020",
              "section 1.7.1 p. 61 (ranges), 1.7.3 p. 65 (speeds, column -150/3.5), 2.1.3 p. 77 (DressPack limits)",
              "https://storage.googleapis.com/bucket-two-leobotics/product/manual-robot-ABB-irb-7600-500-1-en.pdf",
              "reseller copy of the ABB document")
FANUC_CRX = doc("FANUC Collaborative Robot CRX-10iA, CRX-10iA/L catalog", "RCRX(E)-02", "02", "2020-08",
                "p. 2, Specifications, column CRX-10iA/L", "https://www.fanuc.com/fmm/my/product/catalog/RCRX(E)-02.pdf",
                "FANUC")
FANUC_LRM = doc("FANUC Robot LR Mate 200iD series catalog", "LRMateiD(E)-07c", "07c", "2022-04",
                "p. 2, Specifications, column LR Mate 200iD",
                "https://www.fanuc.co.jp/en/product/catalog/pdf/robot/LRMateiD(E)-07c.pdf", "FANUC")
FANUC_M20 = doc("FANUC Robot M-10iA / M-20iA catalog", "RM-10iA(E)-07", "07", "2018-04",
                "p. 3, Specifications, column M-20iA", "https://www.fanuc.com/fmm/my/product/catalog/RM-10iA(E)-07.pdf",
                "FANUC")
FANUC_R2000 = doc("FANUC Robot R-2000iC series catalog", "RR-2000iC(E)-09a", "09a", "2022-04",
                  "p. 2, Specifications, column R-2000iC/165F",
                  "https://fanuc.co.jp/en/product/catalog/pdf/robot/RR-2000iC(E)-09a.pdf", "FANUC")
SIA20D = doc("MOTOMAN SDA/SIA series catalog", "KAEP C940440 18F <6>-0", "<6>-0", "2020-10",
             "p. 11, MOTOMAN-SIA20D/F manipulator specifications",
             "https://yaskawaindia.in/admin/uploads/products/SDA_SIA-Series_Catalog.pdf", "Yaskawa India")
RS007N = doc("Standard Specifications RS007N-B", "90151-0313DEC", "3rd edition", "2024-09-11",
             "p. 2, item 7 'Axis specification'", "https://kawasakirobotics.com/uploads/sites/2/2022/01/RS007N-B-E.pdf",
             "Kawasaki Robotics")
NACHI_A = doc("MZ10 flyer with spec comparison of MZ07 and MZ10", "R7707E-2", "2", "2025-12",
              "p. 2, 'Spec comparison of MZ07 and MZ10', column MZ07-01",
              "https://www.nachi-fujikoshi.co.jp/dcms_media/other/R7707E-2.pdf", "Nachi-Fujikoshi")
NACHI_B = doc("MZ07 catalog, basic specification of robot", "R7701E-3", "3", "2019-01", "p. 2 (speeds only)",
              "https://www.nachi-fujikoshi.co.jp/dcms_media/other/R7701E-3.pdf", "Nachi-Fujikoshi")
DENSO = doc("DENSO WAVE VS-050/060 product page, Specifications", "none (web page)", "none (web page)",
            "read 2026-11-24", "table 'Standard type', column VS-060; footnotes *4 and *5",
            "https://www.denso-wave.com/en/robot/product/five-six/vs050-060.html", "DENSO WAVE")
MELFA = doc("RV-FR Series Standard Specifications Manual (RV-2/4/7/13/20FR Series)", "BFP-A3470", "Z", "2024-09",
            "printed p. 39 (RV-4FR) and p. 43 (RV-13FRL), tables 'with no internal wiring and piping'; p. 41 and p. 45 "
            "for the -SH models",
            "https://eu-assets.contentstack.com/v3/assets/blt5412ff9af9aef77f/blta5c4b84935903df0/"
            "671f569c46c5da35bb95b606/bfp-a3470z.pdf", "Mitsubishi Electric Europe")
RX160 = doc("Gamme RX160, Robots industriels 6 axes (FR)", "D181.544.01", "V11", "2020-05",
            "page 2, tables 'VITESSE MAXIMALE' and 'PLAGE DE MOUVEMENT', column RX160",
            "https://www.hellopro.fr//documentation/pdf_prod/9/1/5/2821779_aec3afc9e846d6b1ec8f0437ed7cdf14_8992519.pdf",
            "marketplace copy of the Staubli document")
TX2_60 = doc("TX2-60 Range, 6 axis industrial robots, product data sheet", "D181.636.04", "V17", "2026-02",
             "page 2, 'Performance' and 'Work envelope and range of motion', column TX2-60",
             "https://www.staubli.com/content/dam/robotics/products/robots/tx2/TX2-60-6-axis-product-data-sheet-EN.pdf",
             "Staubli")
COMAU23 = doc("Comau Robotics Compact Catalogue (EN)", NONE, NONE, "2023 (file uploaded 2023-06)",
              "PDF page 3, column NS-16-1.65; PDF page 4, column NJ-220-2.7; row 'Stroke (Max Speed)'",
              "https://www.comau.com/wp-content/uploads/2023/06/Comau_Robotics_Compact-Catalogue_EN.pdf", "Comau")
UR_COLLECTIVE = doc("Robot arm Technical specification (collective data sheet UR3e/UR5e/UR10e/UR16e/UR20/UR30)", NONE,
                    "file name 11_2023_collective_data-sheet", "2024-12", "page 1, 'Axis movement'",
                    "https://www.universal-robots.com/media/1829346/11_2023_collective_data-sheet.pdf",
                    "Universal Robots")


def ur_manual(model, number):
    return doc("{} User Manual, PolyScope X, section 3.1 Technical Specifications".format(model), number,
               "Software Version 10.15, Document Version 10.20.620", "2026", "p. 16, 'Joint ranges' and 'Speed'",
               "https://www.universal-robots.com/manuals/EN/PDF/SW10_15/user-manual-{0}-PolyX-PDF_online/"
               "{1}_{0}_User_Manual_PolyScopeX_en_Global.pdf".format(model, number), "Universal Robots")


MECA = doc("User Manual for the Meca500 Industrial Robot, section 3 Technical specifications, Table 7 (R3 and R4)",
           "MC-UM-MECA500", "2026.B", "2025-12-01", "Table 7, R3 column",
           "https://resources.mecademic.com/en/doc/MC-UM-MECA500/latest/manual/technical-specifications.html",
           "Mecademic (online manual)")
EPSON = doc("Industrial Robot: 6-Axis Robots C-C series Manual", "ENM256R7471F", "Rev.2", "2025",
            "p. 151, specifications table, column C8-C901S (C8L)", "https://files.support.epson.com/far/docs/c-c_robot.pdf",
            "Epson America support files")
DOBOT = doc("Dobot CR5 Hardware User Guide", NONE, "Issue V2", "2020-11-19",
            "section 2 Overview, specification table, printed p. 7 (PDF p. 12)",
            "https://download.dobot.cc/dobotscstudio/cr5/en/Dobot-CR5-Hardware-User-Guide.pdf", "Dobot")
DOBOT_CRA = doc("DOBOT CRA series product page, specification table", "none (web page)", "none (web page)",
                "read 2026-11-24", "column CR5A", "https://dobot-robots.com/products/cr-series/cr5.html?lang=en", "Dobot")
HIWIN = doc("Articulated Robot RA610-GC User Manual", "C23UE007", "C23UE007-2412", "2024-12",
            "Table 2-2 Robot specifications, column RA610-1476-GC",
            "https://www.hiwinsupport.com/download/tech_doc/mar/RA610-GC_User_Manual-(E).pdf", "HIWIN")
AUBO = doc("AUBO-i5 Collaborative Robot (Co-Bot), i-Series Industrial, Robot Specifications (brochure)", NONE, NONE, NONE,
           "PDF page 4, 'Axis movement': working range and maximum speed",
           "https://www.netetrade.com/media/aubo-robotics-usa/files/5c7b8264-6b52-4e59-b4c2-a8fc7d6233f8.pdf",
           "AUBO Robotics USA (site platform)")
VIPER = doc("Viper 650/850 Robot with eMB-40/60R User's Guide", "05173-060", "M", "2019-03",
            "Table 8-1, pp. 120-121, column Viper 650",
            "https://robotics.omron.com/wp-content/uploads/2026/07/05173-060_RevM_Viper_650_850_MB60R_UG.pdf", "Omron")
PF400 = doc("PreciseFlex 400 Robot User Manual, Robot Rev D, Appendix A: Product Specifications", "658057",
            "Manual Revision B", "2026", "Appendix A",
            "https://manuals.brooks.com/getmedia/7a141649-e513-4002-a643-f247d58d1c81/PreciseFlex_400D_UserManual_RevB.pdf",
            "Brooks Automation")
CPR_GUIDE = doc("User Guide Mover, for Versions Mover4, Mover5, Mover6", "DOC V16", "2017/07", "2017-07",
                "printed p. 23 (software stops; no values printed)",
                "https://cpr-robots.com/download/DocumentationEN/UserGuide_Mover456.pdf", "Commonplace Robotics")
CPR_DRIVER = doc("Maker ROS driver cpr_robot, src/CPRMover6.cpp (set_MaxVelocity, set_MinPosition, set_MaxPosition) "
                 "and src/Joint.cpp (units: degrees, degrees per second)", "commit 48f6c25e21eb5a63a8c95c15c3629c802fd8b8c2",
                 "48f6c25", "not dated", "CPRMover6.cpp lines 28-45",
                 "https://github.com/CPR-Robots/cpr_robot/blob/48f6c25e21eb5a63a8c95c15c3629c802fd8b8c2/src/CPRMover6.cpp",
                 "Commonplace Robotics (GitHub)")

NO_CABLE = "the documents read state no cable or dress pack option that reduces a range"
UR_CABLE = ("the arm is cabled inside; PolyScope 'Joint Limits' (safety settings) sets a position range and speed per "
            "joint, position accuracy 5 deg (UR10e manual 711-039-00 p. 118, p. 132)")
UR_ELBOW = ("elbow: maker +-360 deg (PolyScope X manual and data sheets); the PolyScope 5 manual of the UR10e "
            "(711-039-00, SW 5.26, p. 18) gives +-160 deg; no PolyScope 5 manual of this model is on disk, so the "
            "source +-180 deg is kept (narrower than +-360, wider than +-160)")


def V(**kw):
    """Velocity overrides {joint: deg/s}."""
    return {j: dict(velocity=v) for j, v in kw.items()}


def merge(*ds):
    out = {}
    for d in ds:
        for j, f in d.items():
            out.setdefault(j, {}).update(f)
    return out


MAKER = {
    # ---------------------------------------------------------------- ABB
    "abb_irb1200_5_90": dict(
        status="verified", variant="IRB 1200-5/0.9 (the datasheet gives one speed column for both IRB 1200 variants)",
        documents=[IRB1200], limits={"joint_6": dict(lower=-400, upper=400)},
        notes=["joint_6: the source had +-360 deg; the maker default is +-400 deg ('Max. rev: +-242' by parameter, "
               "not stored); axis 2 is +130/-100 for the 5/0.9 (footnote 2)",
               "ROS-Industrial ABB URDFs use ABB's zero and signs: the asymmetric axis 2 and 3 ranges match sign for sign"],
        cable_options=[NO_CABLE]),
    "abb_irb2400": dict(
        status="verified", variant="IRB 2400-10 and IRB 2400-16 (1.55 m arm; one table)", documents=[IRB2400],
        notes=["wall mounting (IRB 2400-10 only): axis 1 +-30 deg, axes 1 to 3 at 90 deg/s (footnotes * and **)"],
        cable_options=[NO_CABLE]),
    "abb_irb4600_40_255": dict(
        status="verified", variant="IRB 4600-40/2.55 (one column with the 60/2.05 and 45/2.05)", documents=[IRB4600],
        notes=["the 20/2.50 variant differs on axes 4 to 6"], cable_options=[NO_CABLE]),
    "abb_irb7600_150_350": dict(
        status="verified", variant="IRB 7600-150/3.50", documents=[IRB7600],
        notes=["other IRB 7600 variants are slower (axis 1 75 deg/s, axis 6 160 deg/s)",
               "axis 6 default +-360 deg; up to +-67 revolutions by parameter (not stored)"],
        cable_options=["upper-arm DressPack: axis 5 +-110 deg with the axis 6 bracket; LeanID (option 780-4): axis 6 "
                       "+-220 deg (3HAC023934-001 rev AK, 2.1.3, p. 77)"]),
    # ---------------------------------------------------------------- KUKA
    "kuka_kr16_2": dict(
        status="verified", variant="KR 16-2, floor (column 07)", documents=[dict(K2016, page=K2016["page"] + ", column 07 'KR 16-2'")],
        notes=["ceiling variants have other axis data (table footnote 3)",
               "the URDF uses KUKA's zero and signs: A2 +35/-155 and A3 +154/-130 match sign for sign"],
        cable_options=[NO_CABLE]),
    "kuka_kr6_r900_sixx": dict(
        status="verified", variant="KR 6 R900 sixx, floor (also valid for the W and C variants)", documents=[KAGILUS],
        notes=["ranges are 'Range of motion, software-limited'; speeds 'with rated payload'"],
        cable_options=["energy supply interface on A4 and valves in the in-line wrist; no reduced range stated"]),
    "kuka_lbr_iiwa_14_r820": dict(
        status="verified", variant="LBR iiwa 14 R820", documents=[KIIWA],
        notes=["source values are the data sheet values rounded down in radians (under 0.02 deg)"],
        cable_options=[NO_CABLE]),
    "kuka_kr210_l150": dict(
        status="verified in part",
        variant="KR 210 L150-2 (2000 Series, 150 kg). The descriptor names the KR 210 L150; both documents cover the "
                "L150-2 only",
        documents=[PF0022, K2011],
        limits=merge({"joint_a3": dict(lower=-209)},
                     V(joint_a1=86, joint_a2=84, joint_a3=81, joint_a4=100, joint_a5=110, joint_a6=184)),
        axis_notes=["joint_a2: maker 0/-146 deg in KUKA terms (URDF -56/+90); source -135/-5 in KUKA terms (URDF "
                    "-45/+85) is narrower at both ends and is kept: no range is widened on a document for the L150-2"],
        notes=["convention: the URDF has the upper arm vertical and the forearm horizontal at zero, A2 and A3 about +y "
               "as KUKA's; A2_KUKA = A2_URDF - 90 deg, A3_KUKA = A3_URDF + 90 deg (A1 about +z, range symmetric)",
               "joint_a3 lower: maker -119 deg in KUKA terms is URDF -209 deg (source -210)",
               "the six source speeds (123, 115, 112, 179, 172, 219 deg/s) are not the L150-2 values; they equal the "
               "KR 210 R2700 extra row of KUKA RR/DE/10/0416 (column 22)"],
        cable_options=[NO_CABLE]),
    # ---------------------------------------------------------------- FANUC
    "fanuc_crx10ia_l": dict(
        status="verified", variant="CRX-10iA/L", documents=[FANUC_CRX],
        axis_notes=["joint_2 to joint_6: the catalog states total spans only; the source ranges are symmetric with "
                    "the same spans"],
        notes=["angle mounting restricts the range by payload (note 1)"], cable_options=[NO_CABLE]),
    "fanuc_lrmate200id": dict(
        status="verified in part", variant="LR Mate 200iD (standard arm, 7 kg)", documents=[FANUC_LRM],
        axis_notes=["joint_3: convention not established. FANUC states J3 relative to the horizontal (J2/J3 "
                    "interaction), span 420 deg; the URDF joint is relative to the upper arm, span 275 deg. Not changed",
                    "joint_1 to joint_6 other than joint_3: the catalog states spans only; they equal the source spans"],
        notes=["J1 340 deg standard, 360 deg option (not used)"], cable_options=[NO_CABLE]),
    "fanuc_m20ia": dict(
        status="verified in part", variant="M-20iA (not /20M)", documents=[FANUC_M20],
        axis_notes=["joint_5: maker span 360 deg, source -140/+140 (span 280, the /20M value); endpoints not printed, "
                    "kept (narrower)",
                    "joint_6: maker span 900 deg, source -270/+270; endpoints not printed, kept (narrower)",
                    "joint_2 to joint_4: spans only; equal to the source spans"],
        notes=["J1 340 deg standard, 370 deg option (not used)"], cable_options=[NO_CABLE]),
    "fanuc_r2000ic_165f": dict(
        status="verified in part", variant="R-2000iC/165F (other variants in the table are slower)",
        documents=[FANUC_R2000],
        axis_notes=["joint_2 (-60/+76) and joint_3 (-132/+180): the catalog states spans only (136, 312 deg); the "
                    "end points of these asymmetric ranges are not verified"],
        cable_options=[NO_CABLE]),
    "fanuc_m6ib": dict(
        status="not verified", variant="M-6iB (discontinued)", documents=[],
        axis_notes=["no maker-hosted or distributor-hosted document found; a 2007 copy on a marketplace host was not "
                    "accepted. That copy gives J3 315 deg against the source 340 deg (+-170): check before use"],
        cable_options=["not known"]),
    # ---------------------------------------------------------------- Yaskawa
    "motoman_mh5": dict(
        status="not verified", variant="MH5 (DX100) or MH5S/MH5F (FS100), 706 mm arm; not stated by the source",
        documents=[], axis_notes=["no maker document found on disk; all ranges and speeds not verified"],
        cable_options=["not known"]),
    "motoman_sia20d": dict(
        status="verified", variant="SIA20D (DX100); SIA20F is the same arm on the FS100", documents=[SIA20D],
        notes=["source S, R, T limits are +-3.1415 rad (179.995 deg): rounding"], cable_options=[NO_CABLE]),
    # ---------------------------------------------------------------- Kawasaki
    "kawasaki_rs007n": dict(
        status="verified", variant="RS007N-B (current version; the source does not carry a version letter)",
        documents=[RS007N], cable_options=["option harnesses through the wrist and base; no reduced range stated"]),
    # ---------------------------------------------------------------- Nachi
    "nachi_mz07": dict(
        status="verified in part", variant="MZ07-01 (not MZ07L)", documents=[NACHI_A, NACHI_B],
        axis_notes=["J2: convention not established. Maker -135/+80 deg, source -80/+135 deg: the same span "
                    "mirrored. The catalogs give no axis direction. Not changed",
                    "J3: convention not established. Maker -136/+270 deg (span 406), source -180/+46 deg (span 226): "
                    "the maker measures J3 from another zero. Not changed"],
        notes=["J1, J4 to J6 ranges and all six speeds match"], cable_options=[NO_CABLE]),
    # ---------------------------------------------------------------- Denso
    "denso_vs060": dict(
        status="verified in part", variant="VS-060, standard type", documents=[DENSO],
        limits=V(joint_1=510, joint_2=340, joint_3=393.04, joint_4=540, joint_5=415.5, joint_6=864),
        axis_notes=["joint_3 lower: the maker page prints '+155, -25' in the standard type table and '+155, -125' in "
                    "the dust- and splash-proof table; the source -125 is kept; not verified. If -25 holds, the source "
                    "range is too wide by 100 deg"],
        notes=["the six source speeds were 0.42 to 0.44 of the maker values (scaled in the source)",
               "the maker page carries no document number"],
        cable_options=["communication interface flange-A: J5 +120/-110 deg (footnote *5)",
                       "wall mounting limits J1 (footnote *4)"]),
    # ---------------------------------------------------------------- Mitsubishi
    "melfa_rv4fr": dict(
        status="verified", variant="RV-4FR, standard model without internal wiring and piping", documents=[MELFA],
        cable_options=["-SH models (internal wiring and piping): J6 +-200 deg instead of +-360 (footnote *2)",
                       "wall mounting uses a special J1 range (footnote *1)"]),
    "melfa_rv13frl": dict(
        status="verified", variant="RV-13FRL, standard model without internal wiring and piping", documents=[MELFA],
        cable_options=["-SH models (internal wiring and piping): J6 +-200 deg instead of +-360 (footnote *2)",
                       "wall mounting uses a special J1 range (footnote *1)"]),
    # ---------------------------------------------------------------- Staubli
    "staubli_rx160": dict(
        status="verified", variant="RX160 standard arm (not RX160L, not RX160 HD)", documents=[RX160],
        limits=merge({"joint_1": dict(lower=-160, upper=160)},
                     V(joint_1=200, joint_2=200, joint_3=255, joint_4=315, joint_5=360, joint_6=870)),
        notes=["joint_1: source +-170 deg was wider than the maker +-160 deg",
               "source speeds were the upstream 'nominal' values; the maker table gives maximum speeds",
               "axis 6: software configurable up to +-18000 deg (footnote 1), not stored",
               "the URDF uses Staubli's zero and signs: the asymmetric axis 5 range (+120/-105) matches"],
        cable_options=["cable under the base option; no reduced range stated"]),
    "staubli_tx2_60": dict(
        status="verified", variant="TX2-60 standard arm (not TX2-60L)", documents=[TX2_60],
        limits=merge({"joint_3": dict(lower=-142.5, upper=142.5)}, V(joint_2=410, joint_3=540)),
        notes=["the source held the TX2-60L values on axis 2 speed (385), axis 3 speed (500) and axis 3 range "
               "(+-152.5)",
               "axis 6: software configurable up to +-11250 deg (footnote 1), not stored",
               "the URDF uses Staubli's zero and signs: the asymmetric axis 5 range (+132.5/-121) matches"],
        cable_options=["horizontal or vertical cable outlet at the base; no reduced range stated"]),
    "staubli_tx90": dict(
        status="not verified", variant="TX90 (first TX generation, CS8C); not the TX2-90", documents=[],
        axis_notes=["no maker document on disk (the maker site refuses scripted reads); all ranges and speeds not "
                    "verified"], cable_options=["not known"]),
    # ---------------------------------------------------------------- Comau
    "comau_ns16hand": dict(
        status="verified in part", variant="NS-16-1.65 (the catalog names no separate 'hand' version)",
        documents=[COMAU23],
        limits=merge({"Joint_5": dict(lower=-120, upper=120)},
                     V(Joint_1=155, Joint_2=155, Joint_3=170, Joint_4=360, Joint_5=350, Joint_6=550)),
        axis_notes=["Joint_2: convention not established. Maker -60/+155 deg, source -50/+95 deg. With the same sign "
                    "the source is inside the maker range; with the opposite sign its -50 end is the maker's +50 and "
                    "its +95 end the maker's -95, past the -60 stop. Not changed",
                    "Joint_4, Joint_6: maker +-2700 deg (multi-turn); the source +-360 deg is kept"],
        notes=["Joint_5: source +-180 deg was wider than the maker +-120 deg; the URDF has a straight wrist at zero "
               "(axes 4 and 6 parallel), the maker zero",
               "Joint_3: source -170/+110 equals the maker range",
               "speeds: the source had none (0)"],
        cable_options=[NO_CABLE]),
    "comau_nj220_foundry": dict(
        status="verified in part", variant="NJ-220-2.7, Foundry protection (IP65/67) of the same arm",
        documents=[COMAU23],
        limits=V(Joint_1=100, Joint_2=90, Joint_3=110, Joint_4=130, Joint_5=130, Joint_6=195),
        axis_notes=["Joint_2: convention not established. Maker -95/+75 deg, source -75/+95 deg (mirrored). Not "
                    "changed",
                    "Joint_3: convention not established. Maker -256/-10 deg, source -256/+10 deg: if the conventions "
                    "agree, the source upper end is 20 deg past the maker stop. Not changed",
                    "Joint_1: maker +-180 deg, source +-90 deg (narrower); the controller zero is not established from "
                    "a maker drawing, kept",
                    "Joint_4, Joint_6: maker +-2700 deg (multi-turn); the source +-360 deg is kept"],
        notes=["the source joints are 'continuous' with these limits written in; lithocam now loads them as revolute",
               "speeds: the source had none (0)"],
        cable_options=[NO_CABLE]),
    # ---------------------------------------------------------------- Universal Robots
    "ur3e": dict(
        status="verified in part", variant="UR3e", documents=[ur_manual("UR3e", "718-710-00"), UR_COLLECTIVE],
        axis_notes=[UR_ELBOW, "wrist_3_joint: maker 'infinite'; the source +-360 deg is kept"],
        cable_options=[UR_CABLE]),
    "ur5e": dict(
        status="verified in part", variant="UR5e", documents=[ur_manual("UR5e", "718-732-00"), UR_COLLECTIVE],
        axis_notes=[UR_ELBOW], cable_options=[UR_CABLE]),
    "ur16e": dict(
        status="verified in part", variant="UR16e", documents=[ur_manual("UR16e", "718-757-00"), UR_COLLECTIVE],
        axis_notes=[UR_ELBOW], cable_options=[UR_CABLE]),
    # ---------------------------------------------------------------- others
    "mecademic_meca500_r3": dict(
        status="verified", variant="Meca500 R3 (R3 speed column of Table 7)", documents=[MECA],
        notes=["6_joint: maker +-36000 deg (100 turns); the source +-180 deg is kept"], cable_options=[NO_CABLE]),
    "epson_c8_c901s": dict(
        status="verified", variant="C8-C901S (C8L, 900 mm arm, standard environment)", documents=[EPSON],
        axis_notes=["coupled J2/J3 restricted areas for three J1 bands (section 2.5.3, p. 68) are drawn as figures, "
                    "not numbers: not stored, not verified"],
        notes=["J6 can be set from +-540 to 3600 deg on request (footnote *3); +-540 is the standard"],
        cable_options=[NO_CABLE]),
    "dobot_cr5": dict(
        status="verified", variant="CR5 (2020 Hardware User Guide); the CR5A (CRA series) is a later model",
        documents=[DOBOT, DOBOT_CRA],
        limits=V(joint3=180, joint4=180, joint5=180, joint6=180),
        notes=["the source speeds 3.89 rad/s (223 deg/s) on joint3 to joint6 are the CR5A wrist values (CR3A on "
               "joint3); the CR5 guide gives 180 deg/s on all six joints, and the CR5A page 180 deg/s on joint3",
               "source +-6.28 rad (359.82 deg) against +-360: rounding"],
        cable_options=[NO_CABLE]),
    "hiwin_ra610_1476": dict(
        status="verified in part",
        variant="RA610-1476-GC; the source names no series (GA, GB or GC)", documents=[HIWIN],
        axis_notes=["speeds: maker 192, 206, 219, 450, 450, 720 deg/s for the GC series; the source has 40 to 50 % of "
                    "these. Not raised: the source does not name the series, and no speed is raised on a document "
                    "for another variant"],
        notes=["all six ranges match"], cable_options=[NO_CABLE]),
    "aubo_i5": dict(
        status="verified in part",
        variant="AUBO i5, first i-Series generation (CAN bus joints, 924 mm reach); the current i5 (AUBO-CB-iS, "
                "886.5 mm, +-360 deg) is another generation",
        documents=[AUBO],
        limits=V(shoulder_joint=150, upperArm_joint=150, foreArm_joint=150, wrist1_joint=180, wrist2_joint=180,
                 wrist3_joint=180),
        axis_notes=["ranges: maker +-175 deg, source +-3.04 rad (174.18 deg), 0.82 deg narrower; kept"],
        notes=["the brochure carries no document number, revision or date",
               "speeds: the source had none (0)"],
        cable_options=[NO_CABLE]),
    "adept_viper_s650": dict(
        status="verified in part",
        variant="Viper 650 (Omron). The source names the Adept Viper s650; no maker document read states that the two "
                "are the same arm",
        documents=[VIPER],
        axis_notes=["J6: maker +-360 deg, source +-180 deg; not widened (variant not established)"],
        notes=["J1 to J5 ranges and all six speeds match the Viper 650 column"], cable_options=[NO_CABLE]),
    "precise_pf400": dict(
        status="verified in part",
        variant="PreciseFlex 400 Rev D, 400 mm Z, standard reach; the source names no robot revision", documents=[PF400],
        axis_notes=["J2, J3 speeds: maker 360 and 720 deg/s (Rev D); the source 0.5 rad/s on every joint is a "
                    "placeholder. Not raised: the robot revision is not established",
                    "J4 speed: not stated (the fourth speed row of Appendix A is labelled J1)",
                    "J5 (gripper finger): no range or speed in the manual"],
        notes=["J1 0..400 mm, J2 +-93, J3 12..348, J4 +-960 deg match"],
        cable_options=["wrist slip ring with the IntelliGuide gripper; soft limits +-970 deg"]),
    "cpr_mover6": dict(
        status="not verified", basis="maker driver code, no datasheet", variant="Mover6", documents=[CPR_DRIVER, CPR_GUIDE],
        limits=merge({"joint1": dict(lower=-130, upper=130), "joint2": dict(lower=-50, upper=60),
                      "joint3": dict(lower=-110, upper=75), "joint4": dict(lower=-140, upper=140),
                      "joint5": dict(lower=-70, upper=60), "joint6": dict(lower=-120, upper=120)},
                     V(joint1=30, joint2=30, joint3=30, joint4=30, joint5=40, joint6=100)),
        axis_notes=["all values come from the maker's driver code, not a datasheet; the user guide prints no ranges or "
                    "speeds"],
        notes=["convention: the driver publishes /joint_states under the URDF joint names with no offset or sign "
               "(Joint::PublishState, Robot::PublishState), so its limits are in the URDF convention",
               "the source joints are 'continuous' with velocity 30 (deg/s in the driver, read as rad/s: 1719 deg/s)"],
        cable_options=["the gripper cable runs through the joint 5 structure (guide p. 17); no reduced range stated"]),
}


def _rad(deg):
    return round(math.radians(deg), 6)


def apply(rid: str, limits):
    """(joint limits with the maker values applied, maker_data record) for library robot `rid`. `limits` are the
    descriptor joint limits read from the source URDF (rad, rad/s; m, m/s for prismatic joints)."""
    m = MAKER.get(rid)
    if m is None:
        raise KeyError("{}: no maker data record in robot_maker_data.MAKER".format(rid))
    new = copy.deepcopy(limits)
    by = {e["name"]: e for e in new}
    for j, f in m.get("limits", {}).items():
        if j not in by:
            raise KeyError("{}: maker data for unknown joint {}".format(rid, j))
        for k, v in f.items():
            by[j][k] = _rad(v) if k in ("lower", "upper", "velocity") else v
    rec = {"status": m["status"]}
    if m.get("basis"):
        rec["basis"] = m["basis"]
    rec.update(variant=m["variant"], date_checked=DATE_CHECKED, documents=list(m["documents"]))
    for k in ("axis_notes", "notes", "cable_options"):
        if m.get(k):
            rec[k] = list(m[k])
    if new != limits:
        rec["upstream_limits"] = copy.deepcopy(limits)
    return new, rec
